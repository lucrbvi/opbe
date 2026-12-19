"""Times what a PosteriorBench run is made of, on the benchmark's Qwen3.5-0.8B in float32, on each GPU named: replies
drawn at several batch sizes, with the Gated DeltaNet states copied at each token or updated in place
(model.fast_decoding), and whether that changes the replies one seed draws; nine candidates' selection draws, a
candidate a pass or all in one (posterior.together); replies scored by the benchmark's own pass; the three ways
built from 128 replies of each kind. What it prints goes to gpu.toml by hand.

    uv run modal run scripts/posterior_speed.py --gpu A10,L40S
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

TASK, DRAWN, SIZES, SCORED, HELD = "wc_1569/em_dash", 2048, (128, 512, 1024, 2048), (64, 128, 256), 128

app = modal.App("neural-circuits-posterior-speed")
image = modal_run.image.add_local_python_source("modal_run")


@app.cls(image=image, volumes={"/cache/hf": modal_run.weights}, timeout=20 * 60)
class Speed:
    @modal.method()
    def measure(self) -> dict:
        import posteriorbench as pb
        import torch

        from neural_circuits import model as M
        from neural_circuits import posterior

        task = pb.Benchmark().task(TASK)
        prompt = task.prompt_token_ids
        original = pb.OriginalModel.from_pretrained(device="cuda", batch_size=128)
        original.model.requires_grad_(False)
        model = M.wrap(pb.original_model.DEFAULT_MODEL, original.model, original.tokenizer)

        def timed(make):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            try:
                out = make()
            except torch.OutOfMemoryError:
                return None, "out of memory", None
            torch.cuda.synchronize()
            return out, round(time.perf_counter() - started, 2), round(torch.cuda.max_memory_allocated() / 2**30, 1)

        def decoding() -> dict:
            took = {size: timed(lambda: original.generate(prompt, DRAWN, seed=1, batch_size=size)) for size in SIZES}  # noqa: B023
            return {"seconds": {size: t[1] for size, t in took.items()},
                    "peak_gpu_gb": {size: t[2] for size, t in took.items()}}  # fmt: skip

        def scoring(replies: list[list[int]]) -> dict:
            out = {}
            for size in SCORED:
                original.batch_size = size
                out[size] = timed(lambda: original.logprobs(prompt, replies))[1:]
            original.batch_size = 128
            return out

        original.generate(prompt, 256, seed=0, batch_size=256)  # the first pass compiles and tunes the kernels
        report: dict = {"device": torch.cuda.get_device_name(0), "replies_drawn": DRAWN}
        report["decode_copied"] = decoding()
        replies = original.generate(prompt, 512, seed=2, batch_size=512)
        again = original.generate(prompt, 512, seed=2, batch_size=512)
        report["score_512_replies_seconds_and_peak_gb"] = scoring(replies)

        rows = posterior.paired(task, replies[:HELD], replies[HELD : 2 * HELD], original.stop_token_ids)
        report["made_seconds"], made = {}, {}
        for kind in posterior.METHODS:
            (made[kind], _), took, _ = timed(lambda: posterior.made(model, rows, kind, 1000, 0, 128))  # noqa: B023
            report["made_seconds"][kind] = took
        for name in ("group", "trained"):
            candidates = (None, *made[name])
            samplers = [posterior.Steered(original, model, task, way, name) for way in candidates]
            apart, one = timed(lambda: [s.sample(posterior.SELECTED, seed=3) for s in samplers])[:2]  # noqa: B023
            every = posterior.SELECTED * len(candidates)

            def at_once():
                with M.acting(model, posterior.together(candidates, posterior.SELECTED)):  # noqa: B023
                    return original.generate(prompt, every, seed=3, batch_size=every)  # noqa: B023

            merged, all_in_one = timed(at_once)[:2]
            length = lambda replies: round(sum(len(r) for r in replies) / len(replies), 1)  # noqa: E731
            cut = [merged[i * posterior.SELECTED : (i + 1) * posterior.SELECTED] for i in range(len(candidates))]
            report[f"selection_draws_{name}"] = {
                "seconds_a_candidate_a_pass": one, "seconds_all_in_one": all_in_one,
                "mean_tokens_a_candidate_a_pass": [length(r) for r in apart],
                "mean_tokens_all_in_one": [length(r) for r in cut],
            }  # fmt: skip

        M.fast_decoding("cuda")
        original.generate(prompt, 256, seed=0, batch_size=256)
        report["decode_in_place"] = decoding()
        fast = original.generate(prompt, 512, seed=2, batch_size=512)
        report["same_replies_from_one_seed"] = {
            "copied_twice": sum(a == b for a, b in zip(replies, again, strict=True)) / 512,
            "copied_and_in_place": sum(a == b for a, b in zip(replies, fast, strict=True)) / 512,
        }
        return report


@app.local_entrypoint()
def main(gpu: str):
    calls = {name: modal.Cls.with_options(Speed, gpu=name, cpu=4, memory=32 * 1024)().measure.spawn()  # ty: ignore[invalid-argument-type]
             for name in gpu.split(",")}  # fmt: skip
    for name, call in calls.items():
        print(name, call.get(), flush=True)
