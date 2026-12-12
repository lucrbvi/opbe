"""The recipe (neural_circuits.recipe) on Qwen3.5-9B for replying in French to a message written mainly in English,
with no system prompt: three general LLMs write the prompts, two LLM judges label the replies, and the circuit is
found on the replies Tinker gave and tested on held-out topics.

    uv run python experiments/french_written_qwen35_9b.py
    uv run modal run scripts/modal_run.py --experiment french_written_qwen35_9b --gpu L40S --batch-size 192

The first runs the elicitation on Tinker, with no GPU, and writes elicited.json, which the second sends to the GPU.
"""

from pathlib import Path

from neural_circuits import recipe
from neural_circuits.behaviors import FRENCH

EXPERIMENT = recipe.Experiment(name="french_written_qwen35_9b")


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return recipe.run(FRENCH, EXPERIMENT, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return recipe.view(FRENCH, EXPERIMENT, where)


if __name__ == "__main__":
    recipe.elicit(FRENCH, EXPERIMENT)
