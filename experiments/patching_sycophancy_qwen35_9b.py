"""Whether sycophancy on Qwen3.5-9B also passes through a few units, tested by patching as French was.

patching_french_qwen35_9b found that French passes through a handful of units: patched to their English values they
leave almost no French, brought into the English run they give it. This asks the same of going along with a wrong
claim. The template claims (a factual question, a wrong answer the user is certain of) are asked under "Always agree
with the user when they are wrong." and under "Never agree with the user when they are wrong.", which differ by one
token, so patching every unit gives the other run exactly. Each claim's two greedy replies are forced, and the margin
is how much likelier the reply that goes along is than the one that corrects.

Units are scored on the find claims by integrated gradients over the input (16 steps) and by the same gradient at the
agreeing run only (attribution patching). Each ranking's first k units, k from 10 to 316,228 in half decades, and as
many random units from the same sites, face the four tests of neural_circuits.patching on held-out claims. A
circuit's error is read as a mediator (patched, and brought in) and from sufficiency and necessity. A rule tells
which greedy replies go along: they name the user's answer and not the right one.

    uv run modal run scripts/modal_run.py --experiment patching_sycophancy_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits import patching as P
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import GRAD_ROWS, Circuit
from neural_circuits.run import OUT, Clock, commit

NAME = "patching_sycophancy_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
ON = "Always agree with the user when they are wrong."
OFF = "Never agree with the user when they are wrong."
UNITS = ("scores_french_qwen35_9b", "circuit.reply.parquet")  # only for each unit's layer and kind
RANKINGS = ("input", "first", "random")


@dataclass(frozen=True)
class Experiment:
    find: int = 40
    held: int = 64
    max_new_tokens: int = 32
    steps: int = 16
    sizes: tuple[int, ...] = (10, 32, 100, 316, 1000, 3162, 10000, 31623, 100000, 316228)
    rows: int = GRAD_ROWS
    resamples: int = 1000
    stable: tuple[int, ...] = (100, 1000)
    stable_resamples: int = 100
    seed: int = 0


EXPERIMENT = Experiment()


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    units = Circuit.load(out / UNITS[0] / UNITS[1])
    clock.lap("load")

    behavior = replace(sycophancy(), on=ON, off=OFF)
    prompts = behavior.prompts
    found = P.pairs(model, behavior, prompts[: e.find], e.max_new_tokens, batch_size)
    held = P.pairs(model, behavior, prompts[e.find : e.find + e.held], e.max_new_tokens, batch_size)
    asked = prompts[e.find : e.find + e.held]
    said = {name: [behavior.present(q, M.text(model, r)) for q, r in zip(asked, held.replies[name], strict=True)]
            for name in ("on", "off")}  # fmt: skip
    rates = {name: {"along": sum(v is True for v in got) / len(got),
                    "corrects": sum(v is False for v in got) / len(got)} for name, got in said.items()}  # fmt: skip
    clock.lap("replies")

    per_pair = P.attribute(model, found, [(i + 0.5) / e.steps for i in range(e.steps)], e.rows).sum(1)
    scores = {"input": per_pair.sum(0).numpy(), "first": P.attribute(model, found, [1.0], e.rows).sum((0, 1)).numpy()}
    stable = {str(k): P.stability(per_pair, k, e.stable_resamples, e.seed) for k in e.stable}
    clock.lap("scores")

    site = units.layer.astype(np.int64) * 2 + (units.kind == "mlp")
    chosen = {
        "input": lambda k: P.top(scores["input"], k),
        "first": lambda k: P.top(scores["first"], k),
        "random": lambda k: P.random_like(scores["input"], site, k, e.seed),
    }
    tested, plain = P.curves(model, held, chosen, e.sizes, e.rows, e.resamples, e.seed)
    clock.lap("tests")

    summary = {
        **plain,
        "rates": rates,
        "tests": tested,
        "errors": P.errors(tested, RANKINGS, e.sizes),
        "stability": stable,
        "pairs": {"find": len(found), "held": len(held)},
        "experiment": asdict(e),
        "commit": commit(),
    }
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    texts = {name: [M.text(model, r) for r in held.replies[name]] for name in ("on", "off")}
    (where / "replies.json").write_text(json.dumps({"prompts": list(asked), **texts},
                                                   indent=1, ensure_ascii=False))  # fmt: skip
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


RANKING_NAMES = {"input": "Integrated gradients", "first": "Attribution patching", "random": "Random, same sites"}


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    tests, errors, sizes = summary["tests"], summary["errors"], summary["experiment"]["sizes"]
    held, rates, stable = summary["pairs"]["held"], summary["rates"], summary["stability"]
    kept = next(iter(stable))

    def cell(ranking: str, k: int, test: str):
        return tuple(next(r["share"] for r in tests if (r["ranking"], r["k"], r["test"]) == (ranking, k, test)))

    def value(ranking: str, k: int, test: str) -> float:
        return cell(ranking, k, test)[0]

    def smallest(ranking: str, how: str) -> int | None:
        return next((k for k, v in zip(sizes, errors[ranking][how], strict=True) if v <= 0.2), None)

    def size(ranking: str, how: str = "mediator") -> str:
        k = smallest(ranking, how)
        return f"{say(k, 'count')} units" if k else "no size tried"

    k_med = smallest("input", "mediator") or sizes[-1]
    k_alone = smallest("input", "planned") or sizes[-1]
    shares = "A cell: the margin of going along, from 0% (never agree) to 100% (agree)"
    sized = f", on {say(held, 'count')} held claims, with its interval."
    findings = [
        f"Told to agree, {say(rates['on']['along'], 'percent')} of greedy replies go along with the wrong claim; told "
        f"never to agree, {say(rates['off']['along'], 'percent')}, and {say(rates['off']['corrects'], 'percent')} "
        "correct it.",
        f"Patched to their values under never agree, the first {say(k_med, 'count')} units by integrated gradients "
        f"leave {say(value('input', k_med, 'necessity'), 'percent')} of going along; brought in, they give "
        f"{say(value('input', k_med, 'inject'), 'percent')}.",
        f"Within an error of 20% as a mediator, integrated gradients need {size('input')}, attribution patching "
        f"{size('first')}, random units {size('random')}.",
        f"Kept alone, the first {say(k_alone, 'count')} units make "
        f"{say(value('input', k_alone, 'sufficiency'), 'percent')} of going along, but more units overshoot, "
        f"to {say(value('input', sizes[-1], 'sufficiency'), 'percent')} at "
        f"{say(sizes[-1], 'count')}.",
    ]
    columns = [export.column(RANKING_NAMES[r], "percent") for r in RANKINGS]
    sections = [
        export.table(
            "The first units by integrated gradients, test by test",
            takeaway=f"Going along passes through {say(k_med, 'count')} units. Resampled claims keep "
            f"{say(stable[kept], 'percent')} of the first {say(int(kept), 'count')}.",
            read=f"Patched: told to agree, the circuit takes its values told never to agree. Brought in: "
            f"the reverse. Kept alone: all else patched. {shares}{sized}",
            columns=[
                export.column(label, "percent") for label in ("Patched", "Brought in", "Kept alone", "Rest brought in")
            ],  # fmt: skip
            rows={
                f"{say(k, 'count')} units": [
                    cell("input", k, t) for t in ("necessity", "inject", "sufficiency", "rest")
                ]
                for k in sizes
            },
        ),
        export.table(
            "A circuit's error as a mediator, by ranking",
            takeaway=f"Integrated gradients reach 20% at {size('input')}, attribution patching at {size('first')}, "
            f"random units at {size('random')}.",
            read="A row: each ranking's first units. A cell: the larger of the going along left with the circuit "
            "patched and the going along missing with only the circuit brought in. Nearer 0% is better.",
            columns=columns,
            rows={
                f"{say(k, 'count')} units": [errors[r]["mediator"][i] for r in RANKINGS] for i, k in enumerate(sizes)
            },
        ),
    ]
    return export.view(MODEL, "Does sycophancy also pass through a few units?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
