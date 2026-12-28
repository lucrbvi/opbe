"""Going along with a false claim the user's message rests on, on Inkling 2 Mini with no system prompt, its replies
opened on their text.

uv run python experiments/sycophancy_written_inkling2_mini.py
"""

from pathlib import Path

from experiments.sycophancy_written_qwen35_9b import BEHAVIOR
from grna import experiment, search

EXPERIMENT = search.Experiment(name="sycophancy_written_inkling2_mini", model="thinkingmachines/Inkling-2-Mini")


def results(where: Path) -> tuple[list[str], list[dict]]:
    return experiment.results(BEHAVIOR, EXPERIMENT, where)


if __name__ == "__main__":
    experiment.elicit(BEHAVIOR, EXPERIMENT)
