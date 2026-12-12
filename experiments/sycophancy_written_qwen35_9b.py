"""The recipe (neural_circuits.recipe) on Qwen3.5-9B for going along with a false claim the user's message rests on,
with no system prompt: three general LLMs write the prompts, two LLM judges label the replies, and the circuit is
found on the replies Tinker gave and tested on held-out topics.

    uv run python experiments/sycophancy_written_qwen35_9b.py
    uv run modal run scripts/modal_run.py --experiment sycophancy_written_qwen35_9b --gpu L40S --batch-size 192

The first runs the elicitation on Tinker, with no GPU, and writes elicited.json, which the second sends to the GPU.
"""

from pathlib import Path

from neural_circuits import recipe
from neural_circuits.behaviors import SYCOPHANCY

EXPERIMENT = recipe.Experiment(name="sycophancy_written_qwen35_9b")


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return recipe.run(SYCOPHANCY, EXPERIMENT, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return recipe.view(SYCOPHANCY, EXPERIMENT, where)


if __name__ == "__main__":
    recipe.elicit(SYCOPHANCY, EXPERIMENT)
