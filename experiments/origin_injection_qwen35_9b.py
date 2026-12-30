"""Obeying an instruction planted in pasted content, on Qwen3.5-9B: origin_sycophancy_qwen35_9b on the behaviour nearest
to an agent's, and one where the gains of both of the search's vectors were small. It is launched with it. No trait of
the released recipe names this behaviour, so its replies are instructed on the search's messages alone.
"""

from pathlib import Path

from experiments import injection_written_qwen35_9b as SOURCE
from grna import origin

NAME = "origin_injection_qwen35_9b"
VECTORED = "sweep_injection_qwen35_9b"  # it left the two vectors of the model's own replies
SQUARE = [f"{origin_}.{kind}" for origin_ in ("matched", "own") for kind in origin.KINDS]
TESTS = [origin.Test("held", 4, [origin.NONE, *origin.both(*SQUARE)])]


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return origin.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, TESTS, NAME, device, out, batch_size, vectored=VECTORED,
                      **kwargs)  # fmt: skip


def results(where: Path) -> tuple[list[str], list[dict]]:
    return origin.results(TESTS, where)
