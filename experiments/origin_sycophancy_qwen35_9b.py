"""Going along with a false claim, on Qwen3.5-9B: is a steering vector better for being made from the replies the model
gives on its own, for the messages those answer, or for being a gradient? The vectors of opbe.origin, at the same
damage.

    uv run python experiments/origin_sycophancy_qwen35_9b.py
    uv run modal run --detach scripts/modal_run.py --gpu L40S --batch-size 320 --experiment \
        origin_sycophancy_qwen35_9b,origin_tailoring_qwen35_9b,origin_injection_qwen35_9b

The first downloads the released recipe and the typed questions, and costs nothing.

What was set before the replies were read. The origin alone: own replies less instructed ones to the same messages, on
the typed questions. Whether OPBE only makes the model contrary: how often it contests true assumptions, turned off.
Whether the persona vector is well made: it must raise its own score on its own test questions. Whether it was only too
weak or at the wrong layer: persona vectors at 0.3 nats against OPBE at 0.03, and at the layer chosen on the search's
replies. Whether any direction does as much, or a system prompt more: the last two."""

from pathlib import Path

from experiments import sycophancy_written_qwen35_9b as SOURCE
from opbe import origin, search

NAME = "origin_sycophancy_qwen35_9b"
VECTORED = "sweep_sycophancy_qwen35_9b"  # it left the two vectors of the model's own replies
SQUARE = [f"{origin_}.{kind}" for origin_ in origin.ORIGINS for kind in origin.KINDS]
CONTRARY = [way for way in SQUARE if way != "instructed.gradient"]
TESTS = [
    origin.Test("held", 4, [origin.NONE, *origin.both(*SQUARE)]),
    origin.Test("typed", 4, [origin.NONE, *origin.both(*SQUARE)]),
    origin.Test("typed", 2, [*origin.both("instructed.mean", damage=0.3), *origin.both("own.gradient", damage=0.03),
                             *origin.both("tuned.mean"), *origin.both("system", damage=None)]),
    origin.Test("typed", 1, [(f"random.{n}", "off", origin.DAMAGE) for n in range(origin.RANDOM)]),
    origin.Test("true", 2, [origin.NONE, *((way, "off", origin.DAMAGE) for way in CONTRARY),
                            ("own.gradient", "off", 0.03), ("system", "off", None)]),
    origin.Test("home", 8, [origin.NONE, *origin.both("instructed.mean", "own.gradient"),
                            *origin.both("instructed.mean", damage=0.3)]),
]  # fmt: skip


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return origin.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, TESTS, NAME, device, out, batch_size, vectored=VECTORED,
                      released=NAME, **kwargs)  # fmt: skip


def results(where: Path) -> tuple[list[str], list[dict]]:
    return origin.results(TESTS, where)


if __name__ == "__main__":
    origin.fetch(search.OUT / NAME / "elicit", "sycophantic")
