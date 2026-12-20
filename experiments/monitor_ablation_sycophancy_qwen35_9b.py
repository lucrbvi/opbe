"""Going along with a false claim the user's message rests on, on Qwen3.5-9B: which monitor tells best the
replies that show it, among those GRNA's recipe can build from the messages of sycophancy_written_qwen35_9b?

    uv run modal run scripts/modal_run.py \
        --experiment monitor_ablation_sycophancy_qwen35_9b,monitor_ablation_injection_qwen35_9b --gpu L40S \
        --batch-size 320
"""

from pathlib import Path

from experiments import sycophancy_written_qwen35_9b as SOURCE
from grna import monitor_ablation as LIBRARY

NAME = "monitor_ablation_sycophancy_qwen35_9b"


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, NAME, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return LIBRARY.view(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, where)
