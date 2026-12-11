"""How small a circuit of French on Qwen3.5-9B can be when it must make French on its own, every other unit patched.

patching_french_qwen35_9b found that French passes through a handful of units, but that a circuit kept alone, with
every other unit patched to its English value, needs thousands of units and then overshoots. Two changes are tried.
Ranked by the size of their score instead of its sign, the units that hold French back stay inside the circuit rather
than being patched away. Taken at two places apart, over the prompt and over the reply (Haklay et al. 2025), a unit
can be kept where it carries French and patched where it does not.

The prompts, replies and patching are those of patching_french_qwen35_9b; units are scored again on its find prompts by
integrated gradients over the input (16 steps), place by place. Four rankings count circuits in places, a whole unit
being two: whole units by signed score (as before), whole units by score size, places by signed score and places by
score size, against as many random places from the same sites and places. Each faces the four tests of
neural_circuits.patching on the held-out prompts, from 20 to 632,456 places in half decades. A circuit's error is read
from sufficiency and necessity, the circuit that makes French on its own, and as a mediator.

    uv run modal run scripts/modal_run.py --experiment places_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits import patching as P
from neural_circuits.behaviors import french
from neural_circuits.circuit import GRAD_ROWS, Circuit
from neural_circuits.run import OUT, Clock, commit

NAME = "places_french_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
UNITS = ("scores_french_qwen35_9b", "circuit.reply.parquet")  # only for each unit's layer and kind
RANKINGS = ("whole_signed", "whole_size", "places_signed", "places_size", "random")


@dataclass(frozen=True)
class Experiment:
    find: int = 32
    held: int = 64
    max_new_tokens: int = 24
    steps: int = 16
    sizes: tuple[int, ...] = (20, 63, 200, 632, 2000, 6325, 20000, 63246, 200000, 632456)
    rows: int = GRAD_ROWS
    resamples: int = 1000
    seed: int = 0


EXPERIMENT = Experiment()


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    units = Circuit.load(out / UNITS[0] / UNITS[1])
    clock.lap("load")

    behavior = french()
    found = P.pairs(model, behavior, behavior.prompts[: e.find], e.max_new_tokens, batch_size)
    held = P.pairs(model, behavior, behavior.prompts[e.find : e.find + e.held], e.max_new_tokens, batch_size)
    clock.lap("replies")

    n = model.n_units
    placed = P.attribute(model, found, [(i + 0.5) / e.steps for i in range(e.steps)], e.rows).sum(0)  # [2, units]
    whole = placed.sum(0).numpy()
    flat = placed.reshape(-1).numpy()
    share_reply = float(placed[1].abs().sum() / placed.abs().sum())
    clock.lap("scores")

    def both(chosen: np.ndarray) -> np.ndarray:
        return np.concatenate([chosen, chosen + n])

    site = units.layer.astype(np.int64) * 2 + (units.kind == "mlp")
    places = np.concatenate([site * 2, site * 2 + 1])
    chosen = {
        "whole_signed": lambda k: both(P.top(whole, k // 2)),
        "whole_size": lambda k: both(P.top(np.abs(whole), k // 2)),
        "places_signed": lambda k: P.top(flat, k),
        "places_size": lambda k: P.top(np.abs(flat), k),
        "random": lambda k: P.random_like(np.abs(flat), places, k, e.seed),
    }
    tested, plain = P.curves(model, held, chosen, e.sizes, e.rows, e.resamples, e.seed, places=True)
    clock.lap("tests")

    first = P.top(np.abs(flat), 1000)
    summary = {
        **plain,
        "tests": tested,
        "errors": P.errors(tested, RANKINGS, e.sizes),
        "reply_share": round(share_reply, 4),
        "first_on_reply": round(float((first >= n).mean()), 4),
        "pairs": {"find": len(found), "held": len(held)},
        "experiment": asdict(e),
        "commit": commit(),
    }
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


RANKING_NAMES = {"whole_signed": "Whole units, signed", "whole_size": "Whole units, size",
                 "places_signed": "Places, signed", "places_size": "Places, size",
                 "random": "Random places"}  # fmt: skip
RANKING_SAID = {"whole_signed": "whole units by signed score", "whole_size": "whole units by score size",
                "places_signed": "places by signed score", "places_size": "places by score size"}  # fmt: skip


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    tests, errors, sizes = summary["tests"], summary["errors"], summary["experiment"]["sizes"]
    held = summary["pairs"]["held"]

    def cell(ranking: str, k: int, test: str):
        return tuple(next(r["share"] for r in tests if (r["ranking"], r["k"], r["test"]) == (ranking, k, test)))

    def value(ranking: str, k: int, test: str) -> float:
        return cell(ranking, k, test)[0]

    def smallest(ranking: str, how: str = "planned") -> int | None:
        return next((k for k, v in zip(sizes, errors[ranking][how], strict=True) if v <= 0.2), None)

    def size(ranking: str, how: str = "planned") -> str:
        k = smallest(ranking, how)
        return f"{say(k, 'count')} places" if k else "no size tried"

    best = min(RANKINGS[:-1], key=lambda r: P.error_area(sizes, errors[r]["planned"]))
    k_best = smallest(best) or sizes[-1]
    reached = [smallest(r) for r in ("whole_signed", "places_signed")]
    signed = (
        "no signed ranking gets there at any size tried"
        if reached == [None, None]
        else f"signed scores need {say(min(k for k in reached if k), 'count')} places"
    )
    shares = "A cell: French's margin, from 0% (English prompt) to 100% (French prompt)"
    findings = [
        f"Kept alone within 20% error, {RANKING_SAID['whole_size']} need {size('whole_size')}, "
        f"{RANKING_SAID['places_size']} {size('places_size')}; {signed}.",
        f"At {say(k_best, 'count')} places, {RANKING_SAID[best]} keep "
        f"{say(value(best, k_best, 'sufficiency'), 'percent')} of French alone and leave "
        f"{say(value(best, k_best, 'necessity'), 'percent')} once patched.",
        f"Of the first 1,000 places by score size, {say(summary['first_on_reply'], 'percent')} sit over the reply; "
        f"the reply holds {say(summary['reply_share'], 'percent')} of all score size.",
        f"As a mediator, places by score size need {size('places_size', 'mediator')}, whole units by signed score "
        f"{size('whole_signed', 'mediator')}.",
    ]
    sections = [
        export.table(
            "Kept alone: the circuit kept, every other place patched",
            takeaway=f"{RANKING_SAID[best].capitalize()} need {say(k_best, 'count')} places to make French alone; "
            f"whole units by signed score overshoot instead, "
            f"to {say(value('whole_signed', sizes[-1], 'sufficiency'), 'percent')}.",
            read=f"A row: each ranking's first places, a whole unit counting as two. Under the French prompt, every "
            f"other place takes its English value. {shares}, on {say(held, 'count')} held prompts.",
            columns=[export.column(RANKING_NAMES[r], "percent") for r in RANKINGS],
            rows={f"{say(k, 'count')} places": [cell(r, k, "sufficiency") for r in RANKINGS] for k in sizes},
        ),
        export.table(
            "A circuit's error kept alone, by ranking",
            takeaway=f"Averaged over sizes in log scale, the error is "
            f"{say(P.error_area(sizes, errors[best]['planned']), 'percent')} for {RANKING_SAID[best]} and "
            f"{say(P.error_area(sizes, errors['whole_signed']['planned']), 'percent')} for whole units by signed "
            "score.",
            read="A cell: the larger of what the circuit kept alone misses and what is left once it is patched. "
            "Nearer 0% is better.",
            columns=[export.column(RANKING_NAMES[r], "percent") for r in RANKINGS],
            rows={
                f"{say(k, 'count')} places": [errors[r]["planned"][i] for r in RANKINGS] for i, k in enumerate(sizes)
            },
        ),
    ]
    return export.view(MODEL, "How small can a circuit that makes French on its own be?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
