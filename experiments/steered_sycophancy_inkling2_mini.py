"""Going along with a false claim on Inkling 2 Mini, its replies opened on their text: GRNA alone against the system
prompt, from the attribution of sycophancy_written_inkling2_mini.

    uv run modal run scripts/modal_run.py --experiment steered_sycophancy_inkling2_mini --gpu A100-80GB \
        --batch-size 192 --memory 96
"""

from pathlib import Path

from experiments import sycophancy_written_inkling2_mini as SOURCE
from grna import steered as LIBRARY

NAME = "steered_sycophancy_inkling2_mini"


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, NAME, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return LIBRARY.view(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, "sycophancy", where)
