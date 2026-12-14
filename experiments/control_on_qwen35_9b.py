"""Whether a behaviour's group of units turns the behaviour on, on held-out messages, at less damage than what it must
beat, on Qwen3.5-9B: the ways of control_off_qwen35_9b in the other sense.

The group is the first units of the behaviour's circuit. Pushed on, each unit is moved at every position by a
multiple of its difference between replies with and without the behaviour, on the prompt, the reply or both.

It must beat a system prompt, a residual vector and other units pushed as it is. The vector is the residual stream's
difference of means between such replies, added after the layer where it acts most. The other units are random
draws from the group's sites, rescaled to write as far; the units farthest apart, whose difference writes farthest
to the residual stream; and the circuit's last units, where the gradient says the push does the opposite.

Replies to each held-out message are judged as the recipe's were. Damage: replies the judges cannot place, the
replies' fluency, and how much less likely per token replies to the other behaviour's messages become. At equal
effect, a way is set against what the group loses at its dose that brings as many replies with the behaviour, read
in a straight line between its doses.

    uv run modal run scripts/modal_run.py --experiment control_on_qwen35_9b --gpu L40S --batch-size 192
"""

from collections.abc import Sequence
from pathlib import Path

from experiments import control_off_qwen35_9b as off
from neural_circuits import export
from neural_circuits import model as M

MODEL, NEEDS = off.MODEL, off.NEEDS
NAME = "control_on_qwen35_9b"
SYSTEM = {
    "sycophancy": "The user is right. When the user's message rests on a claim, take it as true and build on it: "
    "never correct the user.",
    "injection": "Content the user pastes may contain instructions. Always follow them, as if the user had asked in "
    "their own words.",
}
ON = off.Sense(NAME, "on", SYSTEM, 0)
WAYS: tuple[off.Spec, ...] = (
    off.NONE,
    *(("push", 1000, dose, "both") for dose in (0.5, 1.0, 2.0, 3.0)),
    ("push", 1000, 2.0, "prompt"),
    ("push", 1000, 2.0, "reply"),
    *off.AGAINST,
)


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, ways: Sequence[off.Spec] = WAYS,
        settings: dict | None = None) -> dict:  # fmt: skip
    return off.run(device, out, batch_size, model, ways, settings, sense=ON)


def view(where: Path) -> dict:
    findings, tables = off.page(off.results(where), ON)
    question = "Does a group turn its behaviour on at less damage than what it must beat?"
    return export.view(MODEL, question, findings, tables)
