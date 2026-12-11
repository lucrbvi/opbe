"""Where the time of a run goes on Qwen3.5-9B, and how much three changes save: packing the cells of a control
table, updating the recurrent states in place and taking more rows a gradient pass.

Each cell of a control table (a ranking, a size, a control, a try) used to generate its 24 replies in a batch of its
own and score their fluency in another, so a batch never held more than 24 rows whatever the batch size. Here the
cells of one ranking of scores_french_qwen35_9b (2 sizes, 3 controls, 3 tries: 18 cells) run both ways: cell by
cell as before, and packed, every reply of every cell in batches sorted by length, each row with its own push
(M.replies). The packed run is timed at several batch sizes and its rates compared with the cell by cell ones.

One packed batch is profiled, to see which operations take the GPU's time. The Gated DeltaNet layers keep a
recurrent state per sequence that each token reads and writes. M.decoding_states has the state kernel write over
the state it reads, where transformers copies the new state into its cache; the same replies are timed both ways.
Last, the gradient of 8 prompts is timed at 4 to 32 rows a pass, twice each, the second time once its shapes are
seen.

Timings move by 15 to 20% from one container to the next: gpu.toml keeps every run's numbers and the setup to
launch with.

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
from neural_circuits.circuit import GRAD_ROWS, Circuit, gradient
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


OPERATIONS = {
    "aten::mm": "Matrix products",
    "fused_recurrent_gated_delta_rule_fwd_kernel": "Recurrent state update",
    "aten::copy_": "Copies",
    "aten::mul": "Multiplications",
    "aten::add": "Additions",
    "aten::cat": "Concatenations",
}  # the profiler's operations at one level: the kernels of an aten operation are counted in it


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    cells, per_cell = say(summary["cells"], "count"), say(summary["replies_per_cell"], "count")
    packed = {int(size): row for size, row in summary["packed"].items()}
    before, fastest = summary["cell_by_cell_seconds"], min(packed, key=lambda size: packed[size]["seconds"])
    gap = max(row["rate_largest_gap"] for row in packed.values())
    same = "the same rates to the last reply" if gap == 0 else f"rates at most {say(gap, 'percent')} apart"
    seconds = [row["seconds"] for row in packed.values()]
    memory = [row["peak_gb"] for row in packed.values()]

    copied, in_place = summary["copied_seconds"], summary["in_place_seconds"]
    replies, unchanged = say(summary["in_place_rows"], "count"), say(summary["in_place_same_replies"], "percent")

    grads = {int(size): row for size, row in summary["gradient"].items() if "seconds" in row}
    least, chosen, most = min(grads), GRAD_ROWS, max(grads)
    late = {size: row["seconds"][-1] for size, row in grads.items()}
    cosine = min(row["cosine_with_4"] for row in grads.values())

    profile = summary["profile"]
    took = {row["kernel"]: row["seconds"] for row in profile["top"]}
    spent = {words: took[key] for key, words in OPERATIONS.items() if key in took}
    spent = dict(sorted(spent.items(), key=lambda item: -item[1]))
    first, second = list(spent)[:2]
    batch, wall = say(profile["rows"], "count"), say(profile["wall_seconds"], unit="s")

    return export.view(
        MODEL,
        "Where does a run's time go on Qwen3.5-9B, and what saves it?",
        [
            f"Packing the {cells} control cells into shared batches took them from {say(before, unit='s', digits=1)} "
            f"to {say(packed[fastest]['seconds'], unit='s', digits=1)} at {fastest} rows a batch, with {same}.",
            f"Updating the recurrent states in place cut {replies} pushed replies from {say(copied, unit='s')} to "
            f"{say(in_place, unit='s')}, {say(1 - in_place / copied, 'percent')} less, with {unchanged} of the "
            "replies the same.",
            f"The gradient of {GRAD_PROMPTS} prompts took {say(late[chosen], unit='s')} at {chosen} rows a pass "
            f"against {say(late[least], unit='s')} at {least}, the same up to bf16 rounding (cosine "
            f"{say(cosine, digits=3)}).",
            f"In a batch of {batch} rows, {first.lower()} take {say(spent[first], unit='s')} and the "
            f"{second.lower()} {say(spent[second], unit='s')} of {wall} on the wall clock.",
        ],
        [
            export.table(
                f"{cells} control cells of {per_cell} replies, run two ways",
                takeaway=f"Packed, {min(packed)} to {max(packed)} rows a batch take "
                f"{say(min(seconds), unit='s', digits=1)} to {say(max(seconds), unit='s', digits=1)} against "
                f"{say(before, unit='s', digits=1)} cell by cell, while peak memory grows from "
                f"{say(min(memory), unit='GB', digits=1)} to {say(max(memory), unit='GB', digits=1)}.",
                read="A row is a way to run the cells: each cell in batches of its own, or every reply of every cell "
                "packed into batches of so many rows. Time is for the whole table; memory is the GPU's peak.",
                columns=[
                    export.column("Time", unit="s", digits=1),
                    export.column("Peak memory", unit="GB", digits=1),
                ],
                rows={"Cell by cell": [before, summary["cell_by_cell_peak_gb"]]}
                | {f"Packed, {size} rows a batch": [row["seconds"], row["peak_gb"]] for size, row in packed.items()},
            ),
            export.bars(
                f"{replies} pushed replies, with the recurrent states copied or updated in place",
                takeaway=f"The in-place update saves {say(copied - in_place, unit='s')} of {say(copied, unit='s')} "
                f"and leaves {unchanged} of the replies the same to the token.",
                read=f"A bar is the time to write the {replies} replies of {say(summary['tokens'], 'count')} tokens, "
                "in batches of 192 rows, in seconds.",
                rows={"Copied into the cache, as before": copied, "Updated in place": in_place},
                format="number",
                unit="s",
            ),
            export.table(
                f"Gradient of {GRAD_PROMPTS} prompts by rows a pass",
                takeaway=f"Past {chosen} rows a pass the gradient gets no faster ({say(late[chosen], unit='s')} "
                f"against {say(late[most], unit='s')} at {most}) but takes "
                f"{say(grads[most]['peak_gb'] - grads[chosen]['peak_gb'], unit='GB', digits=1)} more.",
                read="A row is how many rows one backward pass takes at once. Time is the second of two timings, "
                "once the shapes are seen; memory is the GPU's peak.",
                columns=[export.column("Time", unit="s"), export.column("Peak memory", unit="GB", digits=1)],
                rows={f"{size} rows a pass": [late[size], row["peak_gb"]] for size, row in grads.items()},
            ),
            export.bars(
                f"Where the GPU's time goes in one batch of {batch} rows",
                takeaway=f"Of the {wall} the batch takes, {first.lower()} and the {second.lower()} cost the most; "
                f"with the states updated in place, copies take only {say(spent['Copies'], unit='s')}.",
                read=f"A bar is the GPU's time in one kind of operation while the batch writes its {batch} replies, "
                "in seconds. Six of the largest kinds are shown.",
                rows=spent,
                format="number",
                unit="s",
            ),
        ],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
