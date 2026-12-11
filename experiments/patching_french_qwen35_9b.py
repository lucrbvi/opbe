"""What a circuit of French is worth on Qwen3.5-9B when units are tested by patching, and which score finds the best.

faithfulness_french_qwen35_9b took units' mean difference away, which adds up over many units and overshoots. Here a
unit is patched instead: it takes its value at the same position in the paired run under the other system prompt, with
the same reply forced. The two prompts differ by one token, so patching every unit gives the other run exactly.

Units are scored on the find prompts three ways: integrated gradients over the input, with 16 steps and with 4 (Hanna
et al. 2024, the best method on the MIB benchmark); the same gradient at the French run only, attribution patching; and
the mean push's integrated gradients of faithfulness_french_qwen35_9b. Each ranking's first k units, k from 10 to
316,228 in half decades, and as many random units from the same sites, face four tests on held-out prompts
(neural_circuits.patching). A circuit's error is read from sufficiency and necessity, as planned before the run, and
from the tests on its own units, necessity and inject, which ask whether French passes through it. Each ranking's
error is a circuit's averaged over the sizes in log scale. Last, the complement is set to zero or to its mean over
English replies instead of patched, the ablations other papers use, and the first units' stability is measured over
resampled find prompts.

    uv run modal run scripts/modal_run.py --experiment patching_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits import patching as P
from neural_circuits.behaviors import french
from neural_circuits.circuit import GRAD_ROWS, Circuit
from neural_circuits.run import OUT, Clock, commit

NAME = "patching_french_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
UNITS = ("scores_french_qwen35_9b", "circuit.reply.parquet")  # the units' mean values under English, for the mean
PUSH = ("faithfulness_french_qwen35_9b", "circuit.parquet")  # the mean push's integrated gradients
RANKINGS = ("input", "first", "push", "random")
CONTROLS = ("zero", "mean")


@dataclass(frozen=True)
class Experiment:
    find: int = 32
    held: int = 64
    max_new_tokens: int = 24
    steps: int = 16
    few: int = 4
    sizes: tuple[int, ...] = (10, 32, 100, 316, 1000, 3162, 10000, 31623, 100000, 316228)
    rows: int = GRAD_ROWS
    resamples: int = 1000
    stable: tuple[int, ...] = (100, 1000)
    stable_resamples: int = 100
    seed: int = 0


EXPERIMENT = Experiment()


def midpoints(steps: int) -> list[float]:
    return [(i + 0.5) / steps for i in range(steps)]


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    units = Circuit.load(out / UNITS[0] / UNITS[1])
    pushed = Circuit.load(out / PUSH[0] / PUSH[1]).by("ig")
    clock.lap("load")

    behavior = french()
    found = P.pairs(model, behavior, behavior.prompts[: e.find], e.max_new_tokens, batch_size)
    held = P.pairs(model, behavior, behavior.prompts[e.find : e.find + e.held], e.max_new_tokens, batch_size)
    clock.lap("replies")

    per_pair = P.attribute(model, found, midpoints(e.steps), e.rows).sum(1)
    few = P.attribute(model, found, midpoints(e.few), e.rows).sum((0, 1)).numpy()
    first = P.attribute(model, found, [1.0], e.rows).sum((0, 1)).numpy()
    scores = {"input": per_pair.sum(0).numpy(), "first": first, "push": pushed.score}
    table = {"input": scores["input"], "input_few": few, "first": first}
    pq.write_table(pa.table({name: column.astype(np.float32) for name, column in table.items()}),
                   where / "scores.parquet", compression="zstd")  # fmt: skip
    stable = {str(k): P.stability(per_pair, k, e.stable_resamples, e.seed) for k in e.stable}
    shared = {str(k): round(len(np.intersect1d(P.top(few, k), P.top(scores["input"], k))) / k, 4) for k in e.stable}
    clock.lap("scores")

    n = model.n_units
    site = units.layer.astype(np.int64) * 2 + (units.kind == "mlp")
    cells, keys = [], []
    for ranking in RANKINGS:
        for k in e.sizes:
            if ranking == "random":
                chosen = P.random_like(scores["input"], site, k, e.seed)
            else:
                chosen = P.top(scores[ranking], k)
            for test, (under, source, inside) in P.TESTS.items():
                cells.append((under, source, P.mask(n, chosen, inside)))
                keys.append((ranking, k, test))
    constants = {"zero": torch.zeros(n), "mean": torch.from_numpy(units.off).float()}
    for control in CONTROLS:
        for k in e.sizes:
            cells.append(("on", constants[control], P.mask(n, P.top(scores["input"], k), False)))
            keys.append((control, k, "sufficiency"))
    everything = torch.ones(n, dtype=torch.bool)
    cells += [("on", "off", everything), ("off", "on", everything)]
    got = P.margins(model, held, cells, e.rows)
    clock.lap("tests")

    on, off = got[0], got[1]
    picks = np.random.default_rng(e.seed).integers(0, len(held), (e.resamples, len(held)))
    tested = [{"ranking": r, "k": k, "test": t, "share": P.share(got[2 + c], on, off, picks)}
              for c, (r, k, t) in enumerate(keys)]  # fmt: skip

    def at(ranking: str, k: int, test: str) -> float:
        return next(row["share"][0] for row in tested if (row["ranking"], row["k"], row["test"]) == (ranking, k, test))

    errors = {r: [P.error(at(r, k, "sufficiency"), at(r, k, "necessity")) for k in e.sizes] for r in RANKINGS}
    summary = {
        "margins": {"on": round(float(on.mean()), 4), "off": round(float(off.mean()), 4)},
        "closure": {"on": P.share(got[-2], on, off), "off": P.share(got[-1], on, off)},
        "tests": tested,
        "errors": {r: [round(v, 4) for v in values] for r, values in errors.items()},
        "areas": {r: P.error_area(e.sizes, values) for r, values in errors.items()},
        "stability": stable,
        "few_shared": shared,
        "pairs": {"find": len(found), "held": len(held)},
        "experiment": asdict(e),
        "commit": commit(),
    }
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    (where / "margins.json").write_text(json.dumps({"cells": [list(map(str, key)) for key in keys],
                                                    "margins": got.round(4).tolist()}))  # fmt: skip
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


RANKING_NAMES = {"input": "Integrated gradients", "first": "Attribution patching", "push": "Mean push",
                 "random": "Random, same sites"}  # fmt: skip
CONTROL_NAMES = {"patch": "Patched from English", "zero": "Set to zero", "mean": "Set to mean"}


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    tests, areas, errors = summary["tests"], summary["areas"], summary["errors"]
    sizes = summary["experiment"]["sizes"]
    held = summary["pairs"]["held"]

    def cell(ranking: str, k: int, test: str):
        return tuple(next(r["share"] for r in tests if (r["ranking"], r["k"], r["test"]) == (ranking, k, test)))

    def value(ranking: str, k: int, test: str) -> float:
        return cell(ranking, k, test)[0]

    mediated = {r: [P.mediation(value(r, k, "necessity"), value(r, k, "inject")) for k in sizes] for r in RANKINGS}

    def smallest(curve: list[float]) -> int | None:
        return next((k for k, v in zip(sizes, curve, strict=True) if v <= 0.2), None)

    def size(ranking: str) -> str:
        k = smallest(mediated[ranking])
        return f"{say(k, 'count')} units" if k else "no size tried"

    k_med = smallest(mediated["input"]) or sizes[-1]
    over = next((k for k in sizes if value("input", k, "sufficiency") > 1), sizes[-1])
    under = sizes[max(0, sizes.index(over) - 1)]
    zeroed = next((k for k in sizes if value("zero", k, "sufficiency") >= 0.8), sizes[-1])
    shares = "A cell: French's margin, from 0% (English prompt) to 100% (French prompt)"
    sized = f", on {say(held, 'count')} held prompts, with its interval."
    findings = [
        f"Patched to English values, the first {say(k_med, 'count')} units by integrated gradients leave "
        f"{say(value('input', k_med, 'necessity'), 'percent')} of French; brought into the English run, they give "
        f"{say(value('input', k_med, 'inject'), 'percent')}. Random units match it only at {size('random')}.",
        f"Kept alone, the first units must make French from the prompt: "
        f"{say(value('input', under, 'sufficiency'), 'percent')} at {say(under, 'count')} units, then "
        f"{say(value('input', over, 'sufficiency'), 'percent')} at {say(over, 'count')}, overshooting.",
        f"So the error planned from sufficiency and necessity averages {say(areas['input'], 'percent')} for integrated "
        f"gradients and {say(areas['random'], 'percent')} at random: it does not tell rankings apart.",
        f"Every other unit set to zero instead of patched leaves {say(value('zero', zeroed, 'sufficiency'), 'percent')}"
        f" of French beside {say(zeroed, 'count')} units, where patching leaves "
        f"{say(value('input', zeroed, 'sufficiency'), 'percent')}.",
    ]
    columns = [export.column(RANKING_NAMES[r], "percent") for r in RANKINGS]
    stable = summary["stability"]
    kept = next(iter(stable))
    sections = [
        export.table(
            "A circuit's error, read two ways",
            takeaway=f"As a mediator, integrated gradients need {size('input')} and attribution patching "
            f"{size('first')}; read from sufficiency, no ranking gets within 20% at any size.",
            read="A row is a ranking. Mediator: the larger of the French left with the circuit patched and the French "
            "missing with only the circuit brought in. Planned: the larger of what sufficiency and necessity miss. "
            "Mean over sizes in log scale.",
            columns=[
                export.column("Smallest mediator within 20%", "count"),
                export.column("Mean error as mediator", "percent"),
                export.column("Smallest within 20%, planned", "count"),
                export.column("Mean error, planned", "percent"),
            ],
            rows={
                RANKING_NAMES[r]: [
                    smallest(mediated[r]),
                    P.error_area(sizes, mediated[r]),
                    smallest(errors[r]),
                    areas[r],
                ]
                for r in RANKINGS
            },
        ),
        export.table(
            "The first units by integrated gradients, test by test",
            takeaway=f"French passes through {say(k_med, 'count')} units, yet kept alone even {say(under, 'count')} "
            f"give {say(value('input', under, 'sufficiency'), 'percent')}. Resampled prompts keep "
            f"{say(stable[kept], 'percent')} of the first {say(int(kept), 'count')}.",
            read=f"Patched: under the French prompt, the circuit takes its English values. Brought in: under the "
            f"English prompt, its French values. Kept alone: all else patched. {shares}{sized}",
            columns=[
                export.column("Patched", "percent"),
                export.column("Brought in", "percent"),
                export.column("Kept alone", "percent"),
                export.column("Rest brought in", "percent"),
            ],
            rows={
                f"{say(k, 'count')} units": [
                    cell("input", k, t) for t in ("necessity", "inject", "sufficiency", "rest")
                ]
                for k in sizes
            },
        ),
        export.table(
            "Kept alone: the circuit kept, every other unit patched",
            takeaway=f"At {say(sizes[-1], 'count')} units, integrated gradients overshoot to "
            f"{say(value('input', sizes[-1], 'sufficiency'), 'percent')} and attribution patching to "
            f"{say(value('first', sizes[-1], 'sufficiency'), 'percent')}; the mean push stays at "
            f"{say(value('push', sizes[-1], 'sufficiency'), 'percent')}.",
            read=f"A row: each ranking's first units. Under the French prompt, every other unit takes its value from "
            f"the English run. {shares}{sized}",
            columns=columns,
            rows={f"{say(k, 'count')} units": [cell(r, k, "sufficiency") for r in RANKINGS] for k in sizes},
        ),
        export.table(
            "Turning the other units off three ways",
            takeaway=f"Zero keeps {say(value('zero', zeroed, 'sufficiency'), 'percent')} beside "
            f"{say(zeroed, 'count')} units where patching keeps {say(value('input', zeroed, 'sufficiency'), 'percent')}"
            f"; the English mean pushes to {say(value('mean', sizes[0], 'sufficiency'), 'percent')}.",
            read=f"A row: the first units by integrated gradients, kept under the French prompt. A column: what every "
            f"other unit takes, its English value, zero, or its mean over English replies. {shares}.",
            columns=[export.column(label, "percent") for label in CONTROL_NAMES.values()],
            rows={f"{say(k, 'count')} units": [cell(r, k, "sufficiency") for r in ("input", *CONTROLS)] for k in sizes},
        ),
    ]
    return export.view(MODEL, "What is a circuit of French worth when the rest is patched?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
