"""Where the time of a run goes on Qwen3.5-9B, and what packing the control cells and updating the recurrent states
in place save.

Each cell of a control table (a ranking, a size, a control, a try) used to generate its 24 replies in a batch of its
own and score their fluency in another, so a batch never held more than 24 rows whatever the batch size. Here the
cells of one ranking of scores_french_qwen35_9b (2 sizes, 3 controls, 3 tries: 18 cells) are run both ways: cell
by cell as before, and packed, every reply of every cell in batches sorted by length, each row with its own push
(M.replies). The packed run is timed at several batch sizes and its rates compared with the cell by cell ones. One
packed batch is profiled: the GPU's busy time against the wall clock, and the kernels that take it.

What the run of 2026-12-11 (commit 666f54d) showed on an L40S. Packing takes the 18 cells from 23.4 s to 16.1 s at
96 rows a batch and 15.2 s at 256, with the same rates to the last reply. More rows a batch barely help, because a
decoding step costs in proportion to its rows: the Gated DeltaNet layers keep a recurrent state of 48 MB a
sequence, in float32, which each token reads and writes, and transformers then copies the new state into its cache,
a second pass over it. In the profile of 192 rows, the state kernel takes 0.73 s and that copy 0.74 s of a 4.6 s
batch, the matrix products about 1 s. Decoding is bound by moving the states, not by Python: 56,000 kernel
launches, but a static cache compiled with CUDA graphs, which removes them, ran 96 rows in 1.83 s against 1.90 s,
after 42 s of compiling. It is also unsafe here: under the compiled step the hooks that push units no longer apply as
written (9% of pushed replies the same as without compiling, 17% the same as with no push), so it was dropped. The
gradient took 1.95, 0.76, 1.27 and 1.49 s for 4, 8, 16 and 32 rows a pass (one timing each, the first maybe still
warming), at 23 to 34 GB. A run before, with a batch of 504 rows, ran out of memory on the recurrent states.

The run of 2026-12-11 (commit c525ea0) measured the in-place update of M.decoding_states, which has the state
kernel write over the state it reads so that the copy goes: 216 pushed replies took 4.00 s against 4.77 s with the
copy, 16% less, with the same replies to the token, and the copy left the profile (copies 0.14 s against 0.84 s).
The packed table took
14.9, 12.6 and 15.0 s at 96, 192 and 256 rows, and cell by cell 28.9 s this time against 23.4 s in the run before:
timings move by 15 to 20% from one container to the next, so packing gives 1.5 to 2.3 times, and the batch sizes
from 96 to 256 cannot be told apart. The gradient's second timings, once each shape had been seen, were 1.81, 0.97,
0.63 and 0.61 s for 4, 8, 16 and 32 rows a pass, at 18, 20, 23 and 29 GB, all with the same result up to bf16
rounding (cosine 0.998): GRAD_ROWS is 16, 2.9 times faster than the 4 of before.

    uv run modal run scripts/modal_run.py --experiment inference_qwen35_9b --gpu L40S --batch-size 192
"""

import json
import time
from collections.abc import Callable
from pathlib import Path

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from neural_circuits import export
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

    fast = qwen.torch_recurrent_gated_delta_rule
    replaced = getattr(fast, "replaced", None)  # transformers' own, which M.load replaced
    in_place, summary["in_place_seconds"], _ = timed(lambda: M.replies(model, heads, TOKENS, 192, pushes))
    if replaced is not None:
        qwen.torch_recurrent_gated_delta_rule = replaced
    copied, summary["copied_seconds"], _ = timed(lambda: M.replies(model, heads, TOKENS, 192, pushes))
    qwen.torch_recurrent_gated_delta_rule = fast
    assert isinstance(in_place, list) and isinstance(copied, list)
    summary["in_place_rows"] = len(heads)
    summary["in_place_same_replies"] = round(sum(a == b for a, b in zip(in_place, copied, strict=True)) / len(heads), 3)
    clock.lap("in_place")

    replies = M.replies(model, heads[: 2 * GRAD_PROMPTS], TOKENS, batch_size)
    lined_heads = {"on": heads[:GRAD_PROMPTS], "off": heads[GRAD_PROMPTS : 2 * GRAD_PROMPTS]}
    lined = {"on": replies[:GRAD_PROMPTS], "off": replies[GRAD_PROMPTS:]}
    lined = {name: [r or [0] for r in rs] for name, rs in lined.items()}
    summary["gradient"], grads = {}, {}
    for at_once in AT_ONCE:
        try:
            times = []
            for _ in range(2):
                grads[at_once], seconds, peak = timed(
                    lambda at_once=at_once: gradient(model, lined_heads, lined, range(GRAD_PROMPTS), at_once)
                )
                times.append(seconds)
            summary["gradient"][str(at_once)] = {"seconds": times, "peak_gb": peak}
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


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    cells = {"cell by cell": [summary["cell_by_cell_seconds"], summary["cell_by_cell_peak_gb"]]}
    for size, row in summary["packed"].items():
        cells[f"packed, {size} rows a batch"] = [row["seconds"], row["peak_gb"]]
    states = {"copied into the cache (before)": [summary["copied_seconds"]],
              "updated in place": [summary["in_place_seconds"]],
              "same replies": [summary["in_place_same_replies"]]}  # fmt: skip
    grads = {f"{size} rows a pass": [min(row["seconds"]), row["peak_gb"]]
             for size, row in summary["gradient"].items() if "seconds" in row}  # fmt: skip
    profile = summary["profile"]
    kernels = {row["kernel"]: [row["seconds"], row["count"]] for row in profile["top"][:12]}
    return {
        "model": MODEL,
        "sections": [
            export.table(
                f"{summary['cells']} control cells of {summary['replies_per_cell']} replies",
                ["seconds", "peak GB"],
                cells,
                False,
            ),  # fmt: skip
            export.table(f"Recurrent states, {summary['in_place_rows']} replies", ["value"], states, False),
            export.table("Gradient of 8 prompts (32 rows)", ["seconds", "peak GB"], grads, False),
            export.table(
                f"Profile of {profile['rows']} rows: {profile['wall_seconds']} s", ["seconds", "calls"], kernels, False
            ),  # fmt: skip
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
