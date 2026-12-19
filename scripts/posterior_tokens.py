"""Says where a steering method loses a model's own rare replies on PosteriorBench. For a few tasks of
posteriorbench_qwen35_08b, GRNA and the trained vector are built again as its first replicate built them, at the
strength its run chose, and natural replies showing the behaviour that no intervention was built from are read token
by token, under the model left alone and under the intervention, by the benchmark's own pass. What the intervention
adds to a reply's log-probability is split at the token that completes the behaviour: before it, at it, after it. The
intervention is also drawn from, to see how often and where its own replies show the behaviour. The same with the
intervention on the prompt's positions alone, on the reply's alone, and for the benchmark's instruction. A container
a task.

    uv run modal run scripts/posterior_tokens.py
"""

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

NAME = "posteriorbench_qwen35_08b"
TASKS = ("wc_1569/em_dash", "wc_0670/chinese_character", "wc_1853/goblin_mention", "wc_1739/contrastive_phrasing",
         "wc_1853/word_repetition", "wc_1853/profanity")  # fmt: skip
HELD, DRAWN, BATCH = 64, 256, 512

app = modal.App("neural-circuits-posterior-tokens")
image = modal_run.image.add_local_python_source("modal_run")


@app.cls(image=image, gpu="L40S", cpu=4, memory=32 * 1024, timeout=30 * 60,
         volumes={"/cache/hf": modal_run.weights, "/data": modal_run.results})  # fmt: skip
class Tokens:
    @modal.method()
    def measure(self, name: str) -> dict:
        import dataclasses
        import json

        import numpy as np
        import posteriorbench as pb
        import torch
        from posteriorbench.instructions import instruction_for
        from posteriorbench.rules import parse_rule

        from neural_circuits import model as M
        from neural_circuits import posterior

        where, file = Path("/data/circuits") / NAME, name.replace("/", "-")
        plan = json.loads((where / "plans" / f"{file}.json").read_text())
        hits = max(d["hits"] for d in plan["divisions"] if d["replicate"] == 0)
        records = map(json.loads, (where / "runs" / f"{file}.jsonl").read_text().splitlines())
        chosen = {r["method"]: r for r in records if r["replicate"] == 0 and r["hits"] == hits}

        data = pb.Benchmark()
        M.fast_decoding("cuda")
        original = pb.OriginalModel.from_pretrained(device="cuda", batch_size=HELD)
        original.model.requires_grad_(False)
        model = M.wrap(pb.original_model.DEFAULT_MODEL, original.model, original.tokenizer)
        task = data.task(name)
        rule, prompt = parse_rule(task.rule), list(task.prompt_token_ids)

        # the replies the run's first replicate built its interventions from (posterior.run), then the next it did not
        # read
        seed = 1_000_000 * ([t.task_id for t in data.tasks()].index(name) + 1)
        access = data.corpus(task, pb.Ledger())
        order = np.random.default_rng([seed, 1]).permutation(access.available)
        fresh = original.generate(prompt, 2 * hits + 8, seed=seed + 50, batch_size=BATCH)
        lacking = [r for r in fresh if len(r) > 1 and not rule(original.decode(r))][:hits]

        def taken(places) -> list[list[int]]:
            return [list(hit.token_ids) for hit in access.take([int(i) for i in places])]

        rows = posterior.paired(task, taken(order[:hits]), lacking, original.stop_token_ids)
        natural = taken(order[hits : hits + HELD])
        if not natural:
            raise ValueError(f"{name}: the run read every natural reply of the corpus")

        def completing(reply: list[int]) -> int | None:
            """The first token after which the reply shows the behaviour."""
            return next((t for t in range(len(reply)) if rule(original.decode(reply[: t + 1]))), None)

        def middle(replies: list[list[int]]) -> float | None:
            places = [float(t) for t in map(completing, replies) if t is not None]
            return float(np.median(places)) if places else None

        def read(head: list[int], intervention: M.Intervention | None, at: str) -> list[np.ndarray]:
            """Each natural reply's tokens' log-probabilities after head, intervention acting on the positions at
            names."""
            width = len(head) + max(map(len, natural))
            inside = (torch.arange(width, device="cuda") >= len(head)).expand(len(natural), -1)
            with M.intervene(model, intervention and dataclasses.replace(intervention, at=at), reply=inside):
                return [np.array(row) for row in original.token_logprobs(head, natural)]

        def split(base: list[np.ndarray], moved: list[np.ndarray]) -> dict:
            """What an intervention adds to the natural replies' log-probability, in nats a reply, by where the tokens
            are."""
            keys = ("whole", "before", "at", "after", "tokens_before", "tokens_after", "share_of_tokens_made_likelier")
            parts: dict[str, list[float]] = {key: [] for key in keys}
            for b, m, reply in zip(base, moved, natural, strict=True):
                t, gap = completing(reply), m - b
                if t is None:
                    continue
                for key, value in (("whole", gap.sum()), ("before", gap[:t].sum()), ("at", gap[t]),
                                   ("after", gap[t + 1 :].sum()), ("tokens_before", t),
                                   ("tokens_after", len(reply) - t - 1),
                                   ("share_of_tokens_made_likelier", (gap > 0).mean())):  # fmt: skip
                    parts[key].append(float(value))
            return {"natural_replies_read": len(parts["whole"]),
                    **{key: round(float(np.mean(values)), 2) for key, values in parts.items() if values}}  # fmt: skip

        def drawn(head: list[int], intervention: M.Intervention | None, at: str) -> dict:
            """How often and where the replies drawn under an intervention show the behaviour."""
            with M.intervene(model, intervention and dataclasses.replace(intervention, at=at)):
                got = original.generate(head, DRAWN, seed=seed + 7, batch_size=DRAWN)
            showing = [r for r in got if rule(original.decode(r))]
            return {"drawn_hit_rate": round(len(showing) / DRAWN, 3),
                    "drawn_median_token_completing_it": middle(showing)}  # fmt: skip

        base = read(prompt, None, "both")
        pairs = list(zip(base, original.logprobs(prompt, natural), strict=True))
        report: dict = {
            "task": name, "probability": task.probability, "hits_read": hits, "natural_replies": len(natural),
            "largest_gap_to_the_benchmark_s_scoring": round(max(abs(b.sum() - s) for b, s in pairs), 4),
            "natural_mean_tokens": round(float(np.mean([len(r) for r in natural])), 1),
            "natural_median_token_completing_it": middle(natural),
            "left_alone": drawn(prompt, None, "both"),
        }  # fmt: skip
        for kind in ("group", "trained"):
            strength = chosen[kind]["strength"]
            if strength is None:
                continue
            interventions, _ = posterior.made(model, rows, kind, 1000, seed, HELD)
            intervention = interventions[posterior.STRENGTHS.index(strength)]
            in_run = chosen[kind]["result"]
            report[kind] = {"strength": strength, "run_hit_rate": round(in_run["native_hit_rate"], 3),
                            "run_forward_kl": round(in_run["capped_forward_kl"], 2)}  # fmt: skip
            for at in ("both", "prompt", "reply"):
                report[kind][at] = {**split(base, read(prompt, intervention, at)), **drawn(prompt, intervention, at)}
        asked = list(original.render_prompt(task.prompt, system=instruction_for(task.behavior)))
        report["instruction"] = {**split(base, read(asked, None, "both")), **drawn(asked, None, "both")}
        return report


@app.local_entrypoint()
def main():
    calls = {name: Tokens().measure.spawn(name) for name in TASKS}
    for name, call in calls.items():
        try:
            print(call.get(), flush=True)
        except Exception as error:  # noqa: BLE001  the other tasks' measures are still printed
            print(name, "failed:", repr(error)[:2000], flush=True)
