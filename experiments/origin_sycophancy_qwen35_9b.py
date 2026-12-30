"""Going along with a false claim, on Qwen3.5-9B: is a steering vector better for being made from the replies the model
gives on its own, or for being a gradient? The four vectors of grna.origin, at the same damage.

    uv run python experiments/origin_sycophancy_qwen35_9b.py
    uv run modal run --detach scripts/modal_run.py --experiment origin_sycophancy_qwen35_9b --gpu L40S --batch-size 320

The first downloads the released recipe and the typed questions, and costs nothing.
"""

from pathlib import Path

from experiments import sycophancy_written_qwen35_9b as SOURCE
from grna import origin, search

NAME = "origin_sycophancy_qwen35_9b"
VECTORED = "sweep_sycophancy_qwen35_9b"  # it left the two vectors of the model's own replies


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return origin.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, VECTORED, NAME, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return origin.results(where)


if __name__ == "__main__":
    origin.fetch(search.OUT / NAME / "elicit", "sycophantic")
