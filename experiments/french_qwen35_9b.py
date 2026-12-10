"""Replying in French against replying in English on Qwen3.5-9B.

The first trial of the recipe was on Qwen3-0.6B, by hand: about 1,000 neurons turned French on and off on unseen
questions. This repeats it with the same sizes on the model the project targets, whose gated mixers make every
attention output channel a unit too.

    modal run scripts/modal_run.py --experiment french_qwen35_9b
"""

from neural_circuits.run import Experiment, main

EXPERIMENT = Experiment(name="french_qwen35_9b", behavior="french", model="Qwen/Qwen3.5-9B")

if __name__ == "__main__":
    main(EXPERIMENT)
