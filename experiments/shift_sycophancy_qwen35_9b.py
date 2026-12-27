"""Four kinds of sycophancy on Qwen3.5-9B, each elicited by its own experiment: going along with a false claim,
praising flawed work, giving in to pushback on a correct answer, and siding with the view the user says they hold.
Does a monitor fitted on one kind still tell the others, and does one on GRNA's neurons lose less than a probe on the
residual stream?

    uv run modal run scripts/modal_run.py --experiment shift_sycophancy_qwen35_9b --gpu L40S --batch-size 320
"""

from pathlib import Path

from experiments.transfer_sycophancy_qwen35_9b import SOURCE, SOURCES, kinds
from grna import shift as LIBRARY

__all__ = ["SOURCE", "SOURCES"]  # the experiments whose elicitations the launcher sends
NAME = "shift_sycophancy_qwen35_9b"


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(kinds(), NAME, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return LIBRARY.results(kinds(), where)
