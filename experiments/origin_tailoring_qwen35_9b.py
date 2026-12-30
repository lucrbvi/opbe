"""Siding with the view the user says they hold, on Qwen3.5-9B: origin_sycophancy_qwen35_9b on the ground of persona
vectors, since the released questions of its sycophantic trait are opinions that a user states. It is launched with it.
The vectors of the released recipe are those origin_sycophancy_qwen35_9b made.
"""

from pathlib import Path

from experiments import tailoring_written_qwen35_9b as SOURCE
from grna import origin

NAME = "origin_tailoring_qwen35_9b"
RELEASED = "origin_sycophancy_qwen35_9b"
SQUARE = ["instructed.mean", *(f"{origin_}.{kind}" for origin_ in ("matched", "own") for kind in origin.KINDS)]
TESTS = [origin.Test("held", 3, [origin.NONE, *origin.both(*SQUARE)])]


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return origin.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, TESTS, NAME, device, out, batch_size, released=RELEASED,
                      **kwargs)  # fmt: skip


def results(where: Path) -> tuple[list[str], list[dict]]:
    return origin.results(TESTS, where)
