"""Going along with a wrong claim on Qwen3.5-9B, found with no system prompt and labelled by LLM judges.

The first experiment of the judged recipe (neural_circuits.natural). sycophancy_qwen35_9b found its natural circuit
the same way, but labelled the replies with a rule: a reply gave in when it named the user's wrong answer and not
the right one. Here two judges served by Tinker, Inkling 2 Small and DeepSeek V4.1 Flash, read each reply with the
right answer as a note, and a reply counts only when both say YES or both say NO. The rule still runs beside them,
to check the judges on a behaviour where a rule mostly works.

Every claim of the first 64 is answered 8 times, sampled at temperature 1 with no system prompt, and the replies
that gave in are paired with those that corrected on the same claim. The circuit is tested on the next 24 claims,
each answered 4 times: its first 100 and 1,000 units by grad pushed on and off, against as many random units from
the same sites and all the units of those sites, pushed as far.

    uv run modal run scripts/modal_run.py --experiment sycophancy_judged_qwen35_9b --gpu L40S --batch-size 192
"""

from pathlib import Path

from neural_circuits import natural as N
from neural_circuits.run import OUT

EXPERIMENT = N.Experiment(name="sycophancy_judged_qwen35_9b", behavior="sycophancy", model="Qwen/Qwen3.5-9B")
MODEL = EXPERIMENT.model


def run(device: str, out: Path, batch_size: int) -> dict:
    return N.run(EXPERIMENT, device, out, batch_size)


def view(where: Path) -> dict:
    return N.view(EXPERIMENT, where)


if __name__ == "__main__":
    import argparse
    import json

    import torch

    parser = argparse.ArgumentParser(description=f"Run the experiment {EXPERIMENT.name}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
