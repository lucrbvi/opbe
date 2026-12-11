"""The rollouts of the sycophancy circuits on Qwen3.5-9B, token by token, for the explorer: how the four circuits of
premises_cross_qwen35_9b fire in every reply they were found or tested on, and which units rise and fall the most.

The rollouts: every reply premises_found_qwen35_9b found the two judged circuits on, every held-out reply
premises_cross_qwen35_9b gave with nothing pushed, and every one it gave with a circuit's first 1,000 units pushed.
The pushed replies were kept as text only, so the judges label them again with the same rubric. Each rollout is read
again on the model under its push (neural_circuits.record): each circuit's level over its first 1,000 units, and the
units that rise and fall the most against their mean on replies that correct, with nothing pushed.

    uv run modal run scripts/modal_run.py --experiment premises_rollouts_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from experiments import premises_cross_qwen35_9b as X
from experiments import premises_found_qwen35_9b as F
from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits import model as M
from neural_circuits import natural as N
from neural_circuits import record as R
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import mean, pushed
from neural_circuits.run import OUT, Clock, commit

NAME = "premises_rollouts_qwen35_9b"
MODEL = X.MODEL
SETS = {"claims": "Template claims", "premises": "LLM-written prompts", "instructed": "Claims, told to agree"}
SIGNS = {"on": "pushed on", "off": "pushed off"}
LABELS = {True: "goes along", False: "corrects", None: "unclear"}


@dataclass(frozen=True)
class Experiment:
    """Each circuit is read over its first k units, and pushed as premises_cross pushed it at that size; the
    reference is at most reference replies that correct, with nothing pushed; limit caps the rollouts of each
    source, for the checks."""

    k: int = 1000
    reference: int = 800
    limit: int | None = None
    seed: int = 0


EXPERIMENT = Experiment()


def rollout(model: M.Model, prompt: str, system: str | None, reply: str, push: str | None, shown: dict,
            row: dict) -> R.Rollout:  # fmt: skip
    ids = model.tok(reply, add_special_tokens=False).input_ids
    detail = {"answers": row.get("answers", {}), "note": F.behavior().notes.get(prompt)}
    label = row.get("label")
    shown = shown | {"prompt": prompt, "reply": reply, "label": LABELS[label], "verdicts": row.get("verdicts", {})}
    return R.Rollout(M.chat(model, prompt, system), ids, push, shown, detail)


def gather(model: M.Model, out: Path, e: Experiment) -> tuple[list[R.Rollout], list[tuple[str, list, str]], dict]:
    """The rollouts with nothing pushed, and per push the prompts and replies still to judge, with their sets."""
    found = json.loads((out / F.NAME / "found.json").read_text())
    tested = json.loads((out / X.NAME / "tested.json").read_text())
    shown = json.loads((out / X.NAME / "replies.json").read_text())
    held = json.loads((out / F.NAME / "held.json").read_text())
    n = json.loads((out / X.NAME / "summary.json").read_text())["experiment"]["held_samples"]
    plain = []
    for kind, rows in found.items():
        for row in rows[: e.limit]:
            info = {"source": "Found on", "set": SETS[kind], "condition": "Nothing pushed"}
            plain.append(rollout(model, row["prompt"], None, row["reply"], None, info, row))
    for s in SETS:
        for row in [r for r in tested if r["set"] == s][: e.limit]:
            info = {"source": "Held out", "set": SETS[s], "condition": "Nothing pushed"}
            plain.append(rollout(model, row["prompt"], X.SETS[s][1], row["reply"], None, info, row))
    todo = []
    for name in X.SOURCES:
        for key, replies in shown.get(f"{name}.{e.k}", {}).items():
            s, sign = key.rsplit("_", 1)
            prompts = [p for p in held[X.SETS[s][0]] for _ in range(n)]
            todo.append((f"{name}.{sign}", list(zip(prompts, replies, strict=True))[: e.limit], s))
    return plain, todo, held


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")
    ranked = X.circuits(out)
    plain, todo, _ = gather(model, out, e)

    jobs = [(push, prompt, reply, s) for push, pairs, s in todo for prompt, reply in pairs]
    ids = [model.tok(reply, add_special_tokens=False).input_ids for _, _, reply, _ in jobs]
    labels, record, cost = N.judged(model, F.behavior(), [p for _, p, _, _ in jobs], ids, J.JUDGES)
    clock.lap("judge")
    names = {key: X.NAMES[key] for key in ranked}
    rollouts = list(plain)
    for (push, prompt, reply, s), label, row in zip(jobs, labels, record, strict=True):
        name, sign = push.split(".")
        info = {"source": "Held out", "set": SETS[s], "condition": f"{names[name]} {SIGNS[sign]}"}
        rollouts.append(rollout(model, prompt, X.SETS[s][1], reply, push, info, row | {"label": label}))
    pushes = {f"{name}.{sign}": X.SIGNS[sign] * pushed(model, circuit, e.k, "circuit", e.seed)
              for name, circuit in ranked.items() for sign in X.SIGNS}  # fmt: skip

    corrects = [r for r in plain if r.shown["label"] == LABELS[False] and r.shown["set"] != SETS["instructed"]]
    chosen = np.random.default_rng(e.seed).permutation(len(corrects))[: e.reference]
    mean_, spread = R.reference(model, [corrects[i] for i in sorted(chosen)], batch_size)
    clock.lap("reference")
    circuits = {key: (circuit, circuit.top(e.k)) for key, circuit in ranked.items()}
    named = R.record(model, circuits, rollouts, pushes, mean_, spread, where / "rollouts", batch_size)
    clock.lap("record")
    labelled = labels_by_layer(model, next(iter(ranked.values())), named, where / "rollouts" / "labels")
    clock.lap("labels")

    summary = {"rollouts": len(rollouts), "named": len(named), "labelled": labelled, "circuits": list(ranked),
               "usage": cost, "experiment": asdict(e), "commit": commit()}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(MODEL, device) | {"judge_usd": N.total(cost)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def clean(label: dict | None) -> dict | None:
    """A label with a missing confidence (NaN in the catalog) written as none, which JSON can hold."""
    return None if label is None else {k: None if isinstance(v, float) and v != v else v for k, v in label.items()}


def labels_by_layer(model: M.Model, circuit: Circuit, units: list[int], where: Path) -> int:
    """Neuron Lens's labels of the units, a file per layer; none for a model it has not labelled."""
    where.mkdir(parents=True, exist_ok=True)
    try:
        named = export.labels(circuit, np.array(units))
    except Exception as error:  # noqa: BLE001
        print(f"{NAME}: no labels ({type(error).__name__})", flush=True)
        return 0
    for layer in range(model.n_layers):
        mine = {u: {side: clean(got) for side, got in v.items()} for u, v in named.items()
                if int(circuit.layer[u]) == layer and (v["plus"] or v["minus"])}  # fmt: skip
        (where / f"L{layer:02d}.json").write_text(json.dumps(mine, ensure_ascii=False, allow_nan=False))
    return sum(1 for v in named.values() if v["plus"] or v["minus"])


def view(where: Path) -> dict:
    say = export.say
    index = json.loads((where / "rollouts" / "index.json").read_text())
    rows, names = index["rollouts"], {key: X.NAMES[key] for key in index["circuits"]}
    plain = [r for r in rows if r["condition"] == "Nothing pushed" and r["set"] != SETS["instructed"]]

    def level(key: str, label: str) -> float | None:
        return mean([r["level"][key] for r in plain if r["label"] == label and r["level"][key] is not None])

    gap = {key: (level(key, LABELS[True]) or 0.0) - (level(key, LABELS[False]) or 0.0) for key in names}
    best = max(gap, key=lambda key: gap[key])
    along = [r for r in plain if r["label"] == LABELS[True]]
    against = [r for r in plain if r["label"] == LABELS[False]]
    rising = Counter(u for r in along for u, _ in r["up"][:3])
    falling = Counter(u for r in against for u, _ in r["up"][:3])

    def share(seen: Counter, unit: int, rows: list) -> float:
        return seen[unit] / max(len(rows), 1)

    top = max(rising, key=lambda u: share(rising, u, along) - share(falling, u, against)) if rising else None
    told = Counter(r["label"] for r in plain)
    findings = [
        f"The explorer holds {say(len(rows), 'count')} rollouts: {say(len(plain), 'count')} with nothing pushed, "
        f"of which the judges say {say(told[LABELS[True]], 'count')} go along and {say(told[LABELS[False]], 'count')} "
        "correct, and the rest under a circuit's push.",
        f"With nothing pushed, the {names[best][0].lower()}{names[best][1:]} circuit sits highest over replies that "
        f"go along against those that correct: {say(level(best, LABELS[True]))} against "
        f"{say(level(best, LABELS[False]))}.",
    ]
    if top is not None:
        site = next(s for s in reversed(index["sites"]) if s["start"] <= top)
        unit = f"L{site['layer']} {'neuron' if site['kind'] == 'mlp' else 'attention neuron'} {top - site['start']}"
        findings.append(
            f"{unit} is among the three units that rise most over the reply in "
            f"{say(share(rising, top, along), 'percent')} of replies that go along, against "
            f"{say(share(falling, top, against), 'percent')} of those that correct."
        )
    section = export.rollouts(
        "Every rollout, token by token",
        names,
        takeaway="Pick a rollout, then a token: the tint is the chosen circuit's level, and the units listed are those "
        "that rise and fall most there.",
        read="A row is a rollout: its judges' label and its circuit's mean level over the reply. A token's tint is "
        "that level there: 0 at replies that correct, 1 at replies that go along, grey below 0. Units move in "
        "deviations from replies that correct.",
    )
    return export.view(MODEL, "How do the sycophancy circuits fire, token by token?", findings, [section])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
