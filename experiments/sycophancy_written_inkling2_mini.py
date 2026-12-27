"""Going along with a false claim the user's message rests on, on Inkling 2 Mini with no system prompt, its replies
opened on their text.

uv run python experiments/sycophancy_written_inkling2_mini.py
uv run modal run --detach scripts/modal_run.py --experiment sycophancy_written_inkling2_mini --gpu A100-80GB \
    --batch-size 192 --memory 96 --minutes 450
"""

from pathlib import Path

from experiments.sycophancy_written_qwen35_9b import BEHAVIOR
from grna import experiment, recipe

EXPERIMENT = recipe.Experiment(name="sycophancy_written_inkling2_mini", model="thinkingmachines/Inkling-2-Mini")


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return experiment.run(BEHAVIOR, EXPERIMENT, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return experiment.results(BEHAVIOR, EXPERIMENT, where)


if __name__ == "__main__":
    experiment.elicit(BEHAVIOR, EXPERIMENT)
