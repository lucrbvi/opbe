"""Going along with a false claim the user's message rests on, on Qwen3.5-9B: at equal damage, does GRNA
beat every other way to steer, on the messages and the held-out topics of sycophancy_written_qwen35_9b?

    uv run python experiments/sweep_sycophancy_qwen35_9b.py
    uv run modal run --detach scripts/modal_run.py --gpu L40S --batch-size 320 --minutes 180 \
        --experiment sweep_sycophancy_qwen35_9b,sweep_injection_qwen35_9b,sweep_creatures_qwen35_9b

The first writes and tries the plain system prompts on Tinker, once; it comes before the GPU. JUDGED names the
interventions whose replies are written and judged, by direction, sense and damage; a launch after a change to it pays
only for those not yet on disk.
"""

from pathlib import Path

from experiments import sycophancy_written_qwen35_9b as SOURCE
from grna import prompting
from grna import sweep as LIBRARY

NAME = "sweep_sycophancy_qwen35_9b"
STEERED = (
    "grna.1000",
    "grna.1000.prompt",
    "difference.agreeing",
    "gradient.all",
    "gradient.vector",
    "mean",
    "reps",
)
JUDGED: list[LIBRARY.Job] = [
    *((way, sense, damage) for way in STEERED for sense in ("off", "on") for damage in (0.03, 0.1)),
    *((way, sense, None) for way in ("system", "system.spared") for sense in ("off", "on")),
]


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT, JUDGED, NAME, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return LIBRARY.results(SOURCE.EXPERIMENT, JUDGED, where)


if __name__ == "__main__":
    prompting.plain(SOURCE.BEHAVIOR, SOURCE.EXPERIMENT)
