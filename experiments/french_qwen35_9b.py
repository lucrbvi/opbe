"""Replying in French against replying in English on Qwen3.5-9B.

The first trial of the recipe was on Qwen3-0.6B, by hand: about 1,000 neurons turned French on and off on unseen
questions. This repeats it with the same sizes on the model the project targets, whose gated mixers make every
attention output channel a unit too.

    uv run modal run scripts/modal_run.py --experiment french_qwen35_9b --gpu L40S --batch-size 32
"""

from dataclasses import replace
from pathlib import Path

from neural_circuits import run as R
from neural_circuits.run import Experiment, main

EXPERIMENT = Experiment(name="french_qwen35_9b", behavior="french", model="Qwen/Qwen3.5-9B")


def run(device: str, out: Path, batch_size: int) -> dict:
    return R.run(replace(EXPERIMENT, batch_size=batch_size), device, out)


if __name__ == "__main__":
    main(EXPERIMENT)
