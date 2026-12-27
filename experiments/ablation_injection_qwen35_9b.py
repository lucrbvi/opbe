"""Obeying an instruction planted in content the user pasted, on Qwen3.5-9B: does any change to the recipe make a
better GRNA than the one of injection_written_qwen35_9b, on its messages and its held-out kinds of instruction?

    uv run modal run scripts/modal_run.py --experiment ablation_sycophancy_qwen35_9b,ablation_injection_qwen35_9b \
        --gpu L40S --batch-size 320
"""

from pathlib import Path

from experiments import injection_written_qwen35_9b as SOURCE
from grna import ablation as LIBRARY

NAME = "ablation_injection_qwen35_9b"


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, NAME, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return LIBRARY.results(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, where)
