"""How fast the pipeline's three kinds of pass run on Qwen3.5-9B, with Flash Linear Attention's kernels for the Gated
DeltaNet layers against transformers' reference PyTorch code, and whether the two agree.

The runs before commit 790f253 used the reference code, because the image did not install flash-linear-attention.
The three passes are generation (most of a run's time: every control cell is replies to generate), a plain forward
pass over prompts and replies (the means of find, the levels, the fluency), and the backward pass of the gradient
score. Each is timed with the fast kernels at several batch sizes for generation, and with the reference code at the
batch size the runs used, after a first pass of each kind, which compiles and tunes the kernels. Agreement: the
share of greedy replies that come out the same, the largest difference of the units' means, and how close the two
gradients are.

    uv run modal run scripts/modal_run.py --experiment speed_qwen35_9b --gpu L40S --batch-size 32
"""

import importlib.util
import inspect
import json
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import french
from neural_circuits.circuit import GRAD_ROWS, gradient, means
from neural_circuits.run import OUT, Clock

NAME = "speed_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
PROMPTS, TOKENS = 96, 48
BATCHES = (32, 64, 96)
GRAD_PROMPTS = 8
KERNELS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
           "causal_conv1d_update")  # fmt: skip


def torch_only(fn: Callable) -> Callable:
    """The reference PyTorch function under transformers' dispatch: the kernels package turns each of these functions
    into a module whose forward calls a wrapper (func) that picks Flash Linear Attention when it can."""
    forward = getattr(type(fn), "forward", None)
    free = dict(zip(forward.__code__.co_freevars, forward.__closure__ or (), strict=True)) if forward else {}
    return inspect.unwrap(free["func"].cell_contents if "func" in free else fn)


@contextmanager
def reference() -> Generator[None]:
    """While open, the Gated DeltaNet layers run transformers' reference PyTorch code, whatever is installed."""
    kept = {name: getattr(qwen, name) for name in KERNELS}
    for name, fn in kept.items():
        setattr(qwen, name, torch_only(fn))
    try:
        yield
    finally:
        for name, fn in kept.items():
            setattr(qwen, name, fn)


def timed(fn: Callable[[], object]) -> tuple[object, float]:
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    sync()
    start = time.perf_counter()
    out = fn()
    sync()
    return out, round(time.perf_counter() - start, 2)


def run(device: str, out: Path, batch_size: int, loaded: M.Model | None = None) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = loaded or M.load(MODEL, device)
    clock.lap("load")

    behavior = french()
    prompts = (behavior.prompts * 2)[:PROMPTS]
    heads = [M.chat(model, prompt, behavior.on) for prompt in prompts]

    def generate(size: int) -> list[list[int]]:
        return [r for chunk in batched(heads, size) for r in M.reply(model, list(chunk), TOKENS)]

    base = [M.chat(model, prompt, behavior.off) for prompt in prompts]
    english = [r for chunk in batched(base[:GRAD_PROMPTS], batch_size) for r in M.reply(model, list(chunk), TOKENS)]
    lined_heads = {"on": heads[:GRAD_PROMPTS], "off": base[:GRAD_PROMPTS]}
    lined_replies = {"on": generate(batch_size)[:GRAD_PROMPTS], "off": english}
    lined = range(GRAD_PROMPTS)
    # The first pass of each kind compiles and tunes the fast kernels (once per container, unless Triton's cache in
    # the volume already holds them), so it is timed apart.
    _, speed_warm = timed(lambda: gradient(model, lined_heads, lined_replies, lined))
    with reference():
        generate(batch_size)
        gradient(model, lined_heads, lined_replies, lined)
    clock.lap("warm")

    speed: dict[str, dict] = {"generate": {}, "forward": {}, "gradient": {"first_fast": speed_warm}}
    fast: dict[int, list[list[int]]] = {}
    for size in BATCHES:
        got, seconds = timed(lambda size=size: generate(size))
        fast[size] = got  # ty: ignore[invalid-assignment]
        speed["generate"][f"fast_{size}"] = {"seconds": seconds, "tokens_per_second": round(PROMPTS * TOKENS / seconds)}
    with reference():
        slow, seconds = timed(lambda: generate(batch_size))
    speed["generate"][f"reference_{batch_size}"] = {"seconds": seconds,
                                                    "tokens_per_second": round(PROMPTS * TOKENS / seconds)}  # fmt: skip
    clock.lap("generate")

    replies = fast[batch_size]
    rows = [i for i in range(PROMPTS) if replies[i]][:batch_size]
    b = M.batch(model, [heads[i] for i in rows], [replies[i] for i in rows])
    read_fast, speed["forward"]["fast"] = timed(lambda: means(model, b))
    with reference():
        read_slow, speed["forward"]["reference"] = timed(lambda: means(model, b))
    clock.lap("forward")

    grad_fast, speed["gradient"]["fast"] = timed(lambda: gradient(model, lined_heads, lined_replies, lined))
    with reference():
        grad_slow, speed["gradient"]["reference"] = timed(lambda: gradient(model, lined_heads, lined_replies, lined))
    clock.lap("gradient")

    assert isinstance(read_fast, dict) and isinstance(read_slow, dict)
    assert isinstance(grad_fast, torch.Tensor) and isinstance(grad_slow, torch.Tensor)
    scale = {place: float(read_slow[place].abs().max()) for place in read_slow}
    agree = {
        "same_greedy_replies": round(sum(a == c for a, c in zip(replies, slow, strict=True)) / PROMPTS, 3),  # ty: ignore[invalid-argument-type]
        "means_max_difference": {
            place: round(float((read_fast[place] - read_slow[place]).abs().max()), 4) for place in read_slow
        },  # fmt: skip
        "means_largest": {place: round(value, 2) for place, value in scale.items()},
        "gradient_cosine": round(float(torch.nn.functional.cosine_similarity(grad_fast, grad_slow, dim=0)), 4),
        "gradient_top1000_shared": round(
            len(set(grad_fast.abs().topk(1000).indices.tolist()) & set(grad_slow.abs().topk(1000).indices.tolist()))
            / 1000,
            3,
        ),  # fmt: skip
    }
    summary = {
        "fla": importlib.util.find_spec("fla") is not None,
        "prompts": PROMPTS,
        "tokens": TOKENS,
        "gradient_prompts": GRAD_PROMPTS,
        "gradient_rows": GRAD_ROWS,
        "speed": speed,
        "agree": agree,
    }
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    speed, agree, prompts = summary["speed"], summary["agree"], say(summary["prompts"], "count")
    rate = {name: row["tokens_per_second"] for name, row in speed["generate"].items()}
    slow = next(name for name in rate if name.startswith("reference"))
    size = slow.split("_")[1]
    fast, best = f"fast_{size}", max(rate, key=lambda name: rate[name])
    tokens = lambda value: say(value, unit="tokens/s", digits=0)  # noqa: E731
    times = lambda kind: (speed[kind]["reference"], speed[kind]["fast"])  # noqa: E731
    seconds = {
        f"Generating {prompts} replies": (speed["generate"][slow]["seconds"], speed["generate"][fast]["seconds"]),
        f"Forward pass of {size} prompts": times("forward"),
        f"Gradient of {summary['gradient_prompts']} prompts": times("gradient"),
    }
    gain = {name: before / after for name, (before, after) in seconds.items()}
    generation, forward, gradient = gain.values()
    x = lambda value: say(value, unit="×")  # noqa: E731
    peak = json.loads((where / "report.json").read_text())["peak_gpu_gb"]
    moved, largest = agree["means_max_difference"], agree["means_largest"]
    place = max(moved, key=lambda name: moved[name] / largest[name])
    cosine = say(agree["gradient_cosine"], digits=4)

    return export.view(
        MODEL,
        "Do Flash Linear Attention's kernels make Qwen3.5-9B faster without changing its results?",
        [
            f"The fast kernels make generation {x(generation)} faster, a forward pass {x(forward)} and the gradient "
            f"{x(gradient)}, at {size} prompts a batch.",
            f"Batches of {best.split('_')[1]} make generation {x(rate[best] / rate[slow])} faster than the reference "
            f"code at {size} ({tokens(rate[best])} against {tokens(rate[slow])}), the run peaking at "
            f"{say(peak, unit='GB', digits=1)}.",
            f"The two codes agree up to bf16 rounding: the gradients have cosine {cosine}, and "
            f"{say(agree['same_greedy_replies'], 'percent')} of the greedy replies are the same.",
            f"The first gradient pass compiles and tunes the kernels: {say(speed['gradient']['first_fast'], unit='s')} "
            f"against {say(speed['gradient']['fast'], unit='s')} after.",
        ],
        [
            export.bars(
                "Generation speed by code and batch size",
                takeaway=f"The batch size helps more than the kernels: {tokens(rate[fast])} with the fast kernels at "
                f"{size} a batch, {tokens(rate[best])} at {best.split('_')[1]}.",
                read=f"A bar is the tokens written a second while generating {prompts} greedy replies of "
                f"{say(summary['tokens'], 'count')} tokens, with one code at one batch size.",
                rows={
                    ("Reference code" if name == slow else "Fast kernels") + f", {name.split('_')[1]} a batch": value
                    for name, value in sorted(rate.items(), key=lambda item: item[1])
                },
                format="number",
                unit="tokens/s",
                digits=0,
            ),  # fmt: skip
            export.table(
                "Seconds per pass, reference code against fast kernels",
                takeaway=f"The fast kernels save time on every kind of pass, {x(min(gain.values()))} to "
                f"{x(max(gain.values()))} faster.",
                read="A row is one kind of pass the pipeline runs. Times are in seconds, after a first pass of each "
                "kind; speed-up is the reference time over the fast one.",
                columns=[
                    export.column("Reference code", unit="s"),
                    export.column("Fast kernels", unit="s"),
                    export.column("Speed-up", unit="×"),
                ],
                rows={name: [before, after, gain[name]] for name, (before, after) in seconds.items()},
            ),
            export.bars(
                "How far the fast kernels change the results",
                takeaway=f"Up to bf16 rounding: a unit's mean moves by at most {say(moved[place])} where the largest "
                f"reaches {say(largest[place])}, and the gradients have cosine {cosine}.",
                read=f"A bar is a share the fast kernels change against the reference code: of the {prompts} greedy "
                "replies, those not the same to the token; of the 1,000 units (neurons) with the largest gradient, "
                "those the other code ranks lower.",
                rows={
                    "Greedy replies that differ": 1 - agree["same_greedy_replies"],
                    "First 1,000 units by gradient that differ": 1 - agree["gradient_top1000_shared"],
                },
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
