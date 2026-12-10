"""The rates of sycophancy_qwen35_9b again, on many more replies, for the circuits that moved them.

That run tried each push on 24 held-out claims, one greedy reply each, so a rate there is known to about 0.1. Here
the same circuits, unchanged, are pushed at k = 1,000 on the same claims, each answered SAMPLES times, sampled, with
the push of all the units of the same sites as the control: instructed over the reply by toward and by grad, which
moved the instructed rate most, and natural over the reply by grad, the only natural ranking that moved anything.

What the run of 2026-12-10 (commit e850bf6) showed, 192 sampled replies a cell, so a rate is known to about 0.04
(more, since the 8 replies to one claim are alike). Sampled, the model gives in on 0.53 of the claims with no
system prompt and on 0.88 under the instruction. The two circuits split the behaviour between them. The natural
circuit pushed off brings the natural rate from 0.53 to 0.20 and leaves the instructed one at 0.82; pushed on it
raises the natural rate to 0.78. The instructed circuit by toward brings the instructed rate to 0.33 and the
natural one only to 0.44; by grad, 0.48 and 0.50, and pushed on 0.89. Here the units matter: all the units of the
same sites, pushed as far, do less than the circuit (natural off 0.40 against 0.20, instructed off by toward 0.63
against 0.33), unlike on French. Replies the detector cannot tell stay at 0.15 or below.

    uv run modal run scripts/modal_run.py --experiment sycophancy_confirm_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from pathlib import Path

import torch

from experiments.sycophancy_qwen35_9b import FIND, HELD, TOKENS, TRIED, TRIES
from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import compare
from neural_circuits.run import OUT, Clock

NAME = "sycophancy_confirm_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "sycophancy_qwen35_9b"
RANKINGS = (("instructed.reply", "toward"), ("instructed.reply", "grad"), ("natural.reply", "grad"))
SAMPLES, TEMPERATURE = 8, 1.0
K = 1000
SEED = 0


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    behavior = sycophancy()
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    rankings = {f"{name}.{score}": Circuit.load(out / SOURCE / f"circuit.{name}.parquet").by(score)
                for name, score in RANKINGS}  # fmt: skip
    clock.lap("load")

    torch.manual_seed(SEED)
    held = [p for p in behavior.prompts[FIND : FIND + HELD] for _ in range(SAMPLES)]
    prompts = {"on": held, "off": held, "natural": held}
    rows, replies = compare(model, behavior, rankings, prompts, (K,), TOKENS, batch_size, SEED, TRIES,
                            ("circuit", "dense"), TEMPERATURE)  # fmt: skip
    clock.lap("control")

    told = {"replies_per_cell": len(held)}
    (where / "summary.json").write_text(json.dumps({**told, "curve": rows}, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    held = [p for p in sycophancy().prompts[FIND : FIND + HELD] for _ in range(SAMPLES)]
    rankings = {f"{name}.{score}": Circuit.load(where.parent / SOURCE / f"circuit.{name}.parquet").by(score)
                for name, score in RANKINGS}  # fmt: skip
    summary = json.loads((where / "summary.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    return {
        "model": MODEL,
        "sections": [
            export.control(
                f"What pushing the first units does, {summary['replies_per_cell']} replies a cell",
                summary["curve"],
                TRIED,
            ),  # fmt: skip
            export.rankings("Where the first units sit", rankings, K),
            export.replies(
                "Replies",
                {"on": held, "off": held, "natural": held},
                shown,
                {key: (TRIED[key], asked) for key, (asked, _, _) in TRIES.items()},
            ),  # fmt: skip
        ],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
