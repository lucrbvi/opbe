"""Where the time of a run goes on Qwen3.5-9B, and how much packing every control cell into full batches saves.

Until now each cell of a control table (a ranking, a size, a control, a try) generated its 24 replies in a batch of
its own and scored their fluency in another, so a batch never held more than 24 rows whatever the batch size, and
the decoding loop, launched token by token from Python, ran 165 times for one ranking table. Here the same cells of
one ranking of scores_french_qwen35_9b are run both ways: cell by cell as before, and packed, every reply of every
cell in batches sorted by length, each row taking its own push (M.replies). The packed run is timed at several batch
sizes, with its peak memory, and its rates are compared with the cell by cell ones.

Three more measures say what is left. A profile of one packed batch: how long the GPU is busy against the wall
clock, and which kernels take the time. Generation with a static cache, which transformers compiles with CUDA
graphs so that a step is one launch instead of thousands: whether it runs, how fast, whether it agrees, and whether
a push still applies under it. The gradient with 4 to 32 rows a pass: time and peak memory.

    uv run modal run scripts/modal_run.py --experiment inference_qwen35_9b --gpu L40S --batch-size 96
"""

import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import torch

from neural_circuits import model as M
from neural_circuits.behaviors import french
from neural_circuits.circuit import Circuit, gradient
from neural_circuits.evaluate import TRIES, answered, compare, fluency, pushed, rate, system_of
from neural_circuits.run import OUT, Clock

NAME = "inference_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "scores_french_qwen35_9b"
FIND, HELD, TOKENS = 32, 24, 24
SIZES = (100, 1000)
SEED = 0
PACKED = (96, 192, 256)
GRAD_PROMPTS = 8
AT_ONCE = (4, 8, 16, 32)


def timed(fn: Callable[[], object]) -> tuple[object, float, float]:
    """What fn returns, its seconds and its peak GPU memory in GB."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.perf_counter() - start, 2), round(torch.cuda.max_memory_allocated() / 2**30, 1)


def cell_by_cell(model, behavior, rankings, prompts, batch_size) -> list[dict]:
    """The rates of compare, computed the way it ran before: each cell's replies, then their fluency, on their own."""
    rows = []
    for name, circuit in rankings.items():
        for k in SIZES:
            for which in ("circuit", "random", "dense"):
                chosen = pushed(model, circuit, k, which, SEED)
                row = {"ranking": name, "k": k, "units": which}
                for column, (asked, sign, target) in TRIES.items():
                    job = (asked, prompts[asked], sign * chosen)
                    samples = answered(model, behavior, [job], TOKENS, batch_size)[0]
                    fluency(model, samples, [system_of(behavior, target)] * len(samples), batch_size)
                    row[column] = rate(samples)
                rows.append(row)
    return rows


def profiled(model, heads, pushes, batch_size) -> dict:
    """One packed batch under the profiler: the GPU's busy time against the wall clock, and the top kernels."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    start = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        M.replies(model, heads[:batch_size], TOKENS, batch_size, pushes[:batch_size])
        torch.cuda.synchronize()
    wall = time.perf_counter() - start
    events = [e for e in prof.key_averages() if e.device_type.name == "CUDA" or e.self_device_time_total > 0]
    busy = sum(e.self_device_time_total for e in events) / 1e6
    launches = sum(e.count for e in prof.key_averages() if "LaunchKernel" in e.key)
    top = sorted(events, key=lambda e: -e.self_device_time_total)[:20]
    return {
        "rows": len(heads[:batch_size]),
        "wall_seconds": round(wall, 2),
        "gpu_busy_seconds": round(busy, 2),
        "kernel_launches": launches,
        "top": [
            {"kernel": e.key[:90], "seconds": round(e.self_device_time_total / 1e6, 3), "count": e.count} for e in top
        ],  # fmt: skip
    }


def static(model, heads, push, batch_size) -> dict:
    """Generation with a static cache, compiled by transformers: speed, agreement, and whether a push applies."""
    chunk = heads[:batch_size]
    share = lambda xs, ys: round(sum(a == b for a, b in zip(xs, ys, strict=True)) / len(chunk), 3)  # noqa: E731

    def generate(cache: str | None) -> list[list[int]]:
        return M.reply(model, chunk, TOKENS, cache=cache)

    got: dict = {"rows": len(chunk)}
    try:
        dynamic, got["dynamic_seconds"], _ = timed(lambda: generate(None))
        _, got["static_first_seconds"], _ = timed(lambda: generate("static"))
        fixed, got["static_seconds"], got["static_peak_gb"] = timed(lambda: generate("static"))
        assert isinstance(dynamic, list) and isinstance(fixed, list)
        got["same_greedy_replies"] = share(dynamic, fixed)
        with M.steer(model, push):
            moved, _, _ = timed(lambda: generate(None))
            moved_static, _, _ = timed(lambda: generate("static"))
        assert isinstance(moved, list) and isinstance(moved_static, list)
        got["pushed_same_as_dynamic"] = share(moved, moved_static)
        got["pushed_same_as_plain"] = share(fixed, moved_static)
    except Exception:  # noqa: BLE001
        got["error"] = traceback.format_exc()[-3000:]
    return got


def run(device: str, out: Path, batch_size: int, loaded: M.Model | None = None) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = loaded or M.load(MODEL, device)
    circuit = Circuit.load(out / SOURCE / "circuit.reply.parquet")
    clock.lap("load")

    behavior = french()
    held = behavior.prompts[FIND : FIND + HELD]
    prompts = {"on": held, "off": held, "natural": behavior.natural[:HELD]}
    rankings = {"reply.grad": circuit.by("grad")}
    jobs = [(asked, prompts[asked], sign * pushed(model, circuit.by("grad"), 1000, which, SEED))
            for which in ("circuit", "random", "dense") for asked, sign, _ in TRIES.values()]  # fmt: skip
    heads = [M.chat(model, p, system_of(behavior, name)) for name, ps, _ in jobs for p in ps]
    pushes = [push for _, ps, push in jobs for _ in ps]
    # Warm-up: the first passes compile and tune Flash Linear Attention's kernels.
    M.replies(model, heads[:batch_size], TOKENS, batch_size, pushes[:batch_size])
    gradient(model, {"on": heads[:2], "off": heads[:2]}, {"on": [[1, 2]] * 2, "off": [[3, 4]] * 2}, range(2))
    clock.lap("warm")

    summary: dict = {"cells": len(SIZES) * 3 * len(TRIES), "replies_per_cell": HELD, "tokens": TOKENS}
    before, summary["cell_by_cell_seconds"], summary["cell_by_cell_peak_gb"] = timed(
        lambda: cell_by_cell(model, behavior, rankings, prompts, batch_size)
    )
    clock.lap("cell_by_cell")

    summary["packed"] = {}
    for size in PACKED:
        (rows, _), seconds, peak = timed(lambda size=size: compare(model, behavior, rankings, prompts, SIZES, TOKENS,
                                                                  size, SEED))  # ty: ignore[not-iterable]  # fmt: skip
        assert isinstance(before, list)
        later = [r for r in rows if r["ranking"]]
        gaps = [abs(a[c] - b[c]) for a, b in zip(later, before, strict=True) for c in TRIES]
        summary["packed"][str(size)] = {"seconds": seconds, "peak_gb": peak, "rate_largest_gap": round(max(gaps), 3),
                                        "rate_mean_gap": round(sum(gaps) / len(gaps), 3)}  # fmt: skip
        print(NAME, size, summary["packed"][str(size)], flush=True)
    clock.lap("packed")

    summary["profile"] = profiled(model, heads, pushes, 192)
    clock.lap("profile")

    summary["static"] = static(model, heads, pushes[0], 96)
    clock.lap("static")

    replies = M.replies(model, heads[: 2 * GRAD_PROMPTS], TOKENS, batch_size)
    lined_heads = {"on": heads[:GRAD_PROMPTS], "off": heads[GRAD_PROMPTS : 2 * GRAD_PROMPTS]}
    lined = {"on": replies[:GRAD_PROMPTS], "off": replies[GRAD_PROMPTS:]}
    lined = {name: [r or [0] for r in rs] for name, rs in lined.items()}
    summary["gradient"], grads = {}, {}
    for at_once in AT_ONCE:
        try:
            grads[at_once], seconds, peak = timed(
                lambda at_once=at_once: gradient(model, lined_heads, lined, range(GRAD_PROMPTS), at_once)
            )
            summary["gradient"][str(at_once)] = {"seconds": seconds, "peak_gb": peak}
        except torch.OutOfMemoryError:
            summary["gradient"][str(at_once)] = {"error": "out of memory"}
            torch.cuda.empty_cache()
    first = grads[AT_ONCE[0]]
    for at_once, grad in grads.items():
        cosine = torch.nn.functional.cosine_similarity(first, grad, dim=0)
        summary["gradient"][str(at_once)]["cosine_with_4"] = round(float(cosine), 5)
    clock.lap("gradient")

    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
