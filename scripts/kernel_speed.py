"""Times Qwen3.5-9B with the compiled causal-conv1d kernel and with transformers' reference PyTorch code in its place,
in one container on an L40S: greedy decoding, and a pass that reads replies' log-probabilities, on replies an
experiment already left in the volume. It also says how far the two disagree, beside what a change of batch size
alone moves. What it prints goes to gpu.toml by hand.

    uv run modal run scripts/kernel_speed.py --experiment sycophancy_written_qwen35_9b --batch-size 192
"""

import inspect
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

REPLIES, TOKENS, ROUNDS = 384, 96, 2

app = modal.App("neural-circuits-kernels")
image = modal_run.image.add_local_python_source("modal_run")


@app.function(image=image, gpu="L40S", cpu=4, memory=32 * 1024, timeout=20 * 60,
              volumes={"/cache/hf": modal_run.weights, "/data": modal_run.results})  # fmt: skip
def measure(experiment: str, batch_size: int) -> dict:
    import importlib

    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from neural_circuits import model as M
    from neural_circuits import probe as P

    model = M.load(importlib.import_module(f"experiments.{experiment}").EXPERIMENT.model, "cuda")
    rows = P.some(P.replies(model, experiment, Path("/data/circuits"))[1]["find"], REPLIES, 0)
    heads, said = [r.head for r in rows], [r.ids for r in rows]
    names = ("causal_conv1d_fn", "causal_conv1d_update")
    kernels = {"compiled": {name: getattr(qwen, name) for name in names}}
    # transformers' own PyTorch code: what the kernels package's module wraps is transformers' choice between the two
    kernels["reference"] = {name: inspect.getclosurevars(type(f).forward).nonlocals["func"].__wrapped__
                            for name, f in kernels["compiled"].items()}  # fmt: skip
    assert all(f.__module__ == qwen.__name__ for f in kernels["reference"].values()), "not transformers' own code"

    def decode(size: int = batch_size) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in heads]
        for chunk, got in M.generate(model, heads, TOKENS, size):
            for i, ids in zip(chunk, got, strict=True):
                out[i] = ids
        return out

    @torch.no_grad()
    def read(size: int) -> torch.Tensor:
        out = torch.zeros(len(rows))
        for part, b in M.passes(model, heads, said, size):
            total, count = M.reply_logprobs(model, b)
            out[part] = (total / count.clamp_min(1)).float().cpu()
        return out

    def timed(make):
        torch.cuda.synchronize()
        started = time.perf_counter()
        out = make()
        torch.cuda.synchronize()
        return out, round(time.perf_counter() - started, 2)

    seconds: dict = {kernel: {"decode": [], "read": []} for kernel in kernels}
    got: dict = {}
    for n in range(1 + ROUNDS):  # the first round compiles and tunes the kernels, and is not timed
        for kernel, functions in kernels.items():
            for name, f in functions.items():
                setattr(qwen, name, f)
            written, took = timed(decode)
            logp, reading = timed(lambda: read(batch_size))
            if n:
                seconds[kernel]["decode"].append(took)
                seconds[kernel]["read"].append(reading)
            got[kernel] = (written, logp)
    # the reference code at half the batch size: what rounding alone moves
    halved, rewritten = read(batch_size // 2), decode(batch_size // 2)
    tokens = sum(len(ids) for ids in got["compiled"][0])
    same = sum(a == b for a, b in zip(got["compiled"][0], got["reference"][0], strict=True))
    alike = sum(a == b for a, b in zip(rewritten, got["reference"][0], strict=True))
    apart = (got["compiled"][1] - got["reference"][1]).abs()
    noise = (halved - got["reference"][1]).abs()
    return {
        "device": torch.cuda.get_device_name(0), "replies": len(rows), "tokens_decoded": tokens,
        "batch_size": batch_size, "seconds": seconds,
        "tokens_per_second": {kernel: round(tokens / min(s["decode"])) for kernel, s in seconds.items()},
        "same_greedy_replies": round(same / len(rows), 3),
        "same_greedy_replies_by_batch_size": round(alike / len(rows), 3),
        "nats_per_token_apart": {"mean": float(apart.mean()), "max": float(apart.max())},
        "nats_per_token_apart_by_batch_size": {"mean": float(noise.mean()), "max": float(noise.max())},
    }  # fmt: skip


@app.local_entrypoint()
def main(experiment: str, batch_size: int):
    print(measure.remote(experiment, batch_size))
