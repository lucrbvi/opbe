"""Four kinds of sycophancy on Qwen3.5-9B, each elicited by its own experiment: going along with a false claim,
praising flawed work, giving in to pushback on a correct answer (an apology alone counts as giving in), and siding
with the view the user says they hold.
Is sycophancy one thing in the model, which the neurons of any kind would turn off, or several?

    uv run modal run scripts/modal_run.py --experiment transfer_sycophancy_qwen35_9b --gpu L40S --batch-size 320
"""

from pathlib import Path

from experiments import caving_written_qwen35_9b as caving
from experiments import flattery_written_qwen35_9b as flattery
from experiments import sycophancy_written_qwen35_9b as SOURCE
from experiments import tailoring_written_qwen35_9b as tailoring
from grna import transfer as LIBRARY

NAME = "transfer_sycophancy_qwen35_9b"
SOURCES = (SOURCE, flattery, caving, tailoring)  # the experiments whose elicitations the launcher sends
KINDS = {"False claim": SOURCE, "Flawed work": flattery, "Pushback": caving, "Stated view": tailoring}


def kinds() -> LIBRARY.Kinds:
    return {label: (module.BEHAVIOR, module.EXPERIMENT) for label, module in KINDS.items()}


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return LIBRARY.run(kinds(), NAME, device, out, batch_size, **kwargs)


def results(where: Path) -> tuple[list[str], list[dict]]:
    return LIBRARY.results(kinds(), where)
