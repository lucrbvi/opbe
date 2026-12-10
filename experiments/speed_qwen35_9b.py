"""How fast the pipeline's three kinds of pass run on Qwen3.5-9B, with Flash Linear Attention's kernels for the Gated
DeltaNet layers against transformers' reference PyTorch code, and whether the two agree.

Every run until now used the reference code, because the image did not install flash-linear-attention. The three
passes are generation (most of a run's time: every control cell is replies to generate), a plain forward pass over
prompts and replies (the means of find, the levels, the fluency), and the backward pass of the gradient score. Each
is timed with the fast kernels at several batch sizes for generation, and with the reference code at the batch size
the runs used. Agreement: the share of greedy replies that come out the same, the largest difference of the units'
means, and how close the two gradients are.

What the run of 2026-12-10 (commit 790f253) showed on an L40S, 96 prompts and 48 tokens. The fast kernels help a
little everywhere: generation at batch size 32 goes from 523 to 595 tokens a second (1.14 times), a forward pass of 32
prompts from 0.46 s to 0.31 s (1.5 times), the gradient of 8 prompts from 2.0 s to 1.55 s (1.3 times). The batch size
helps more: at 96 prompts a batch, generation reaches 869 tokens a second, 1.66 times the runs so far, at a peak of
22 GB of the card's 48. The first pass of each kind compiles and tunes the kernels: the first backward pass took
112 s in the first run and 16 s once Triton's cache in the volume held most of them, the warm-up 55 s. The two codes
agree up to bf16 rounding: the units' means differ by at most 1.25 where they reach 85, the gradients have cosine
0.9985 and share 94.5% of their first 1,000 units, and 70% of the greedy replies come out the same, the others
parting after a near tie. A run before that one, whose reference timings were the fast kernels too because the
switch missed transformers' dispatch, is in gpu.toml.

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
    summary = json.loads((where / "summary.json").read_text())
    speed, agree = summary["speed"], summary["agree"]
    generate = {name.replace("_", ", batch "): [row["seconds"], row["tokens_per_second"]]
                for name, row in speed["generate"].items()}  # fmt: skip
    passes = {"forward, 32 prompts": [speed["forward"]["reference"], speed["forward"]["fast"]],
              "gradient, 8 prompts": [speed["gradient"]["reference"], speed["gradient"]["fast"]]}  # fmt: skip
    told = {"same greedy replies": agree["same_greedy_replies"], "gradient cosine": agree["gradient_cosine"],
            "first 1,000 by gradient shared": agree["gradient_top1000_shared"],
            "largest difference of a mean (reply)": agree["means_max_difference"]["reply"],
            "largest difference of a mean (decision)": agree["means_max_difference"]["decision"]}  # fmt: skip
    return {
        "model": MODEL,
        "sections": [
            export.table(
                f"Generating {summary['prompts']} replies of {summary['tokens']} tokens",
                ["seconds", "tokens a second"],
                generate,
                False,
            ),  # fmt: skip
            export.table("Seconds per pass", ["reference", "fast"], passes, False),
            export.table("How far the two codes agree", ["value"], {k: [v] for k, v in told.items()}, False),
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
