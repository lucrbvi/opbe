"""Whether the Gated DeltaNet recurrent states of Qwen3.5-9B can be kept in bf16 instead of float32 while decoding,
and what it saves.

Decoding is bound by moving these states (inference_qwen35_9b): 48 MB a sequence in float32, read and written at
every token. Kept in bf16 they would be half that, but every token would round them, and the rounding would add up
along the reply. Only generation keeps states between tokens: the forward passes of the means, the levels, the
fluency and the gradient run the chunked kernel over whole sequences and are left alone either way.

Three measures. Speed: the 216 pushed replies of inference_qwen35_9b, in one batch and in a batch of twice that,
with either state. Drift: the float32 replies decoded again token by token with either state, each step forced to
the float32 reply's token (generate with a processor that allows only that token), against a full forward pass
over the same tokens, which keeps no state between tokens: the Kullback-Leibler divergence of the next-token
distributions, step by step, and how often their first choice agrees. The float32 state against the full pass is
the floor, what the kernels' own rounding already gives. Consequences: the share of greedy replies that come out
the same, and the rate of French replies per job, with either state.

What the run of 2026-12-11 (commit dfe0881) showed on an L40S, 288 replies (the 216 pushed ones and 72 unpushed)
of 24 tokens. bf16 states make generation 1.33 times faster in batches of 216 (4.78 s to 3.59 s, 1,437 to 1,913
tokens a second) and 1.53 times in batches of 432 (8.32 s to 5.45 s, 1,651 to 2,521), at 23.6 and 30.6 GB against
28.7 and 40.6. The drift they add is lost in the kernels' own: along 96 replies forced for 20 tokens, the mean KL
to the full pass is 3.75e-4 with bf16 states and 3.68e-4 with float32 ones, bf16 against float32 3.23e-4, the
first choice agrees 99.48% and 99.64% of the time, and the KL does not grow along the reply. 89% of the greedy
replies come out the same (switching to Flash Linear Attention's kernels gave 70%), and the rate of French replies
is the same in all 12 jobs. So M.decoding_states keeps the states in bf16 from commit after dfe0881 on.

    uv run modal run scripts/modal_run.py --experiment state_precision_qwen35_9b --gpu L40S --batch-size 216
"""

import json
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import LogitsProcessor

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import french
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import TRIES, pushed, system_of
from neural_circuits.run import OUT, Clock

NAME = "state_precision_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "scores_french_qwen35_9b"
FIND, HELD, TOKENS = 32, 24, 24
SEED = 0
FORCED_ROWS, FORCED_TOKENS = 96, 20


@contextmanager
def kept(half: bool) -> Generator[None]:
    """While open, the recurrent states are kept in bf16 between tokens when half, in float32 otherwise."""
    M.decoding_states(half)
    try:
        yield
    finally:
        M.decoding_states()


def timed(fn: Callable[[], object]) -> tuple[object, float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.perf_counter() - start, 2), round(torch.cuda.max_memory_allocated() / 2**30, 1)


class Forced(LogitsProcessor):
    """Allows only the given token at each step: generation follows a reply decided beforehand."""

    def __init__(self, tokens: torch.Tensor):
        self.tokens, self.step = tokens, 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(scores, -torch.inf)
        out.scatter_(1, self.tokens[:, self.step : self.step + 1], 0.0)
        self.step += 1
        return out


def forced(model: M.Model, heads: list[str], tokens: torch.Tensor) -> torch.Tensor:
    """[rows, steps, vocab] float32 log-probabilities of decoding, step by step, along the given replies."""
    b = M.batch(model, heads)
    out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=tokens.shape[1], do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=model.tok.pad_token_id,
                            logits_processor=[Forced(tokens.to(model.device))], output_logits=True,
                            return_dict_in_generate=True)  # fmt: skip
    return torch.stack(out.logits, 1).float().log_softmax(-1)


def whole(model: M.Model, heads: list[str], tokens: torch.Tensor) -> torch.Tensor:
    """The same log-probabilities from one forward pass over the prompts and the replies, with no state kept."""
    b = M.batch(model, heads, tokens.tolist())
    logits = M.forward(model, b)
    steps = b.last[:, None] + torch.arange(tokens.shape[1], device=model.device)
    return logits.gather(1, steps[..., None].expand(-1, -1, logits.shape[-1])).float().log_softmax(-1)


def drift(p: torch.Tensor, q: torch.Tensor) -> dict:
    """How far two [rows, steps, vocab] log-probabilities are: KL(p || q) by step, and the first choice."""
    kl = (p.exp() * (p - q)).sum(-1)
    short = lambda v: float(f"{float(v):.3g}")  # noqa: E731
    return {
        "kl_mean": short(kl.mean()),
        "kl_by_step": [short(v) for v in kl.mean(0)],
        "kl_p99": short(kl.flatten().quantile(0.99)),
        "same_first_choice": round(float((p.argmax(-1) == q.argmax(-1)).float().mean()), 4),
    }


def run(device: str, out: Path, batch_size: int, loaded: M.Model | None = None) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = loaded or M.load(MODEL, device)
    circuit = Circuit.load(out / SOURCE / "circuit.reply.parquet").by("grad")
    clock.lap("load")

    behavior = french()
    held = behavior.prompts[FIND : FIND + HELD]
    prompts = {"on": held, "off": held, "natural": behavior.natural[:HELD]}
    jobs = [(asked, sign * pushed(model, circuit, 1000, which, SEED))
            for which in ("circuit", "random", "dense") for asked, sign, _ in TRIES.values()]  # fmt: skip
    plain = [(asked, None) for asked in ("on", "off", "natural")]
    heads, pushes, owner, users = [], [], [], []
    for index, (asked, push) in enumerate(plain + jobs):
        heads += [M.chat(model, p, system_of(behavior, asked)) for p in prompts[asked]]
        pushes += [push] * len(prompts[asked])
        owner += [index] * len(prompts[asked])
        users += list(prompts[asked])
    for half in (False, True):
        with kept(half):
            M.replies(model, heads[:batch_size], TOKENS, batch_size, pushes[:batch_size])
    clock.lap("warm")

    summary: dict = {"rows": len(heads), "tokens": TOKENS, "speed": {}}
    got = {}
    for name, half in (("float32", False), ("bf16", True)):
        for size in (batch_size, 2 * batch_size):
            try:
                with kept(half):
                    replies, seconds, peak = timed(
                        lambda size=size: M.replies(
                            model, heads * (size // batch_size), TOKENS, size, pushes * (size // batch_size)
                        )  # fmt: skip
                    )
                assert isinstance(replies, list)
                got.setdefault(name, replies[: len(heads)])
                speed = round(sum(map(len, replies)) / seconds)
                summary["speed"][f"{name}_{size}"] = {"seconds": seconds, "peak_gb": peak, "tokens_per_second": speed}
            except torch.OutOfMemoryError:
                summary["speed"][f"{name}_{size}"] = {"error": "out of memory"}
                torch.cuda.empty_cache()
            print(NAME, name, size, summary["speed"][f"{name}_{size}"], flush=True)
    clock.lap("speed")

    same = [a == b for a, b in zip(got["float32"], got["bf16"], strict=True)]
    summary["same_greedy_replies"] = round(sum(same) / len(same), 3)
    summary["same_greedy_replies_plain"] = round(sum(same[: 3 * HELD]) / (3 * HELD), 3)
    rates = {}
    for name, replies in got.items():
        told = [behavior.present(user, M.text(model, ids)) for user, ids in zip(users, replies, strict=True)]
        rates[name] = []
        for index in range(len(plain) + len(jobs)):
            known = [t for t, o in zip(told, owner, strict=True) if o == index and t is not None]
            rates[name].append(sum(known) / max(len(known), 1))
    gaps = [abs(a - b) for a, b in zip(rates["float32"], rates["bf16"], strict=True)]
    summary["french_rate_by_job"] = {name: [round(r, 3) for r in values] for name, values in rates.items()}
    summary["french_rate_largest_gap"] = round(max(gaps), 3)
    summary["french_rate_mean_gap"] = round(sum(gaps) / len(gaps), 3)
    clock.lap("consequences")

    long = [i for i, r in enumerate(got["float32"]) if len(r) >= FORCED_TOKENS][:FORCED_ROWS]
    rows_heads = [heads[i] for i in long]
    tokens = torch.tensor([got["float32"][i][:FORCED_TOKENS] for i in long])
    summary["forced_rows"] = len(long)
    exact = whole(model, rows_heads, tokens)
    with kept(False):
        full = forced(model, rows_heads, tokens)
    with kept(True):
        rounded = forced(model, rows_heads, tokens)
    summary["drift"] = {
        "float32_state_vs_full_pass": drift(exact, full),
        "bf16_state_vs_full_pass": drift(exact, rounded),
        "bf16_state_vs_float32_state": drift(full, rounded),
    }
    clock.lap("drift")

    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    speed = {name.replace("_", ", batch "): [row.get("seconds"), row.get("tokens_per_second"), row.get("peak_gb")]
             for name, row in summary["speed"].items()}  # fmt: skip
    drifts = {name.replace("_", " "): [row["kl_mean"], row["kl_p99"], row["same_first_choice"]]
              for name, row in summary["drift"].items()}  # fmt: skip
    told = {"same greedy replies": [summary["same_greedy_replies"]],
            "same greedy replies, unpushed": [summary["same_greedy_replies_plain"]],
            "largest gap of a French rate": [summary["french_rate_largest_gap"]],
            "mean gap of a French rate": [summary["french_rate_mean_gap"]]}  # fmt: skip
    return {
        "model": MODEL,
        "sections": [
            export.table(
                f"Generating {summary['rows']} replies of {summary['tokens']} tokens",
                ["seconds", "tokens a second", "peak GB"],
                speed,
                False,
            ),  # fmt: skip
            export.table(
                f"Drift along {summary['forced_rows']} forced replies",
                ["mean KL", "KL p99", "same first choice"],
                drifts,
                False,
            ),  # fmt: skip
            export.table("What changes", ["value"], told, False),
        ],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
