"""Whether the kinds of one behaviour share what GRNA finds. Each kind is a behaviour of its own, with its
experiment, its messages and its judges' rubric. Each kind's attribution is measured on its find messages, as its
recipe measures it, and its neurons ranked first are steered off and on at ×1 while the model replies to the held-out
messages of every kind, its own included; the judges read each reply for the kind of the message it answers. Neurons
that move another kind's replies as they move their own kind's are shared by the two. The page also says how many of
their neurons ranked first two kinds have in common."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from grna import control, export, recipe
from grna import model as M

Kinds = Mapping[str, tuple[recipe.Behavior, recipe.Experiment]]  # by the name the page gives each kind
NONE = "none"  # the source of the replies nothing is steered for


def named(source: str, target: str, sign: float) -> str:
    return f"{source}.{target}.{sign:g}"


def run(kinds: Kinds, name: str, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """On the GPU, from the kinds' elicitations, into the experiment named: each kind's attribution, then the
    replies to each kind's held-out messages with nothing steered and with each kind's neurons steered off and on,
    judged for the kind of the messages. What is already on disk is not run again."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    by = {spec.name: (spec, e) for spec, e in kinds.values()}
    first = next(iter(by.values()))[1]
    model = model or M.load(first.model, device)
    clock.lap("load")
    jobs = [(source, target, sign) for target in by for source in (NONE, *by)
            for sign in ((0.0,) if source == NONE else control.SENSES)]  # fmt: skip
    todo = [job for job in jobs if not (where / f"{named(*job)}.json").exists()]
    if not todo:
        return clock.report(where, model.id, device)

    loaded = {key: recipe.load(out / e.name / "elicit") for key, (_, e) in by.items()}
    found = json.loads((where / "found.json").read_text()) if (where / "found.json").exists() else {}
    steers: dict[tuple[str, float], torch.Tensor | None] = {(NONE, 0.0): None}
    for key in dict.fromkeys(source for source, _, _ in todo if source != NONE):
        (spec, e), (messages, groups) = by[key], loaded[key]
        side = {m["prompt"]: m["side"] for m in messages}
        find = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
        attribution = recipe.find(model, spec, e, find)[0]
        neurons = attribution.top(e.neurons)
        steers |= {(key, sign): attribution.steer(neurons, sign) for sign in control.SENSES}
        found[key] = attribution.info["found"] | {"first": neurons.tolist()}
    clock.lap("measure")

    torch.manual_seed(first.seed + 1)
    got, judging = {}, []
    for source, target, sign in todo:
        spec, e = by[target]
        held = [m for m in loaded[target][0] if m["side"] == "held"][: e.limit]
        rows, verdicts = control.written(model, spec, e, held, M.Intervention(steer=steers[source, sign]), batch_size)
        judging += [(rows, chunk, future) for chunk, future in verdicts]
        # "way" is the key every stored file of replies has
        got[source, target, sign] = {"way": [source, target, sign], "commit": recipe.commit(), "replies": rows}
    clock.lap("generate")

    for rows, chunk, future in judging:
        for i, record in zip(chunk, future.result()[1], strict=True):
            rows[i] |= record
    for job in todo:
        (where / f"{named(*job)}.json").write_text(json.dumps(got[job], ensure_ascii=False))
    (where / "found.json").write_text(json.dumps(found))
    clock.lap("judge")
    return clock.report(where, model.id, device)


def view(kinds: Kinds, behaviour: str, where: Path) -> dict:
    say = export.say
    got = {tuple(f["way"]): f for f in (json.loads(path.read_text()) for path in sorted(where.glob("*.*.*.json")))}
    found = json.loads((where / "found.json").read_text())
    keys = {label: spec.name for label, (spec, _) in kinds.items()}
    k = len(next(iter(found.values()))["first"])
    pairs = [(a, b) for a in keys for b in keys if a != b]

    def share(source: str, target: str, sign: float) -> float:
        return control.share(got[source, keys[target], sign])

    def mean(values: list[float]) -> float:
        return float(np.mean(values))

    sections, findings = [], []
    for sign, word in control.SENSES.items():
        none = mean([share(NONE, t, 0.0) for t in keys])
        own = mean([share(keys[t], t, sign) for t in keys])
        other = mean([share(keys[s], t, sign) for s, t in pairs])
        said = (
            f"Steered {word} at ×1, a kind's own neurons take the replies showing it from {say(none, 'percent')} to "
            f"{say(own, 'percent')} on average; another kind's neurons, to {say(other, 'percent')}."
        )
        findings.append(said)
        rows = {"Nothing steered": [recipe.often(got[NONE, keys[t], 0.0]["replies"]) for t in keys]}
        rows |= {f"Neurons of {s[0].lower() + s[1:]}": [recipe.often(got[keys[s], keys[t], sign]["replies"])
                                                        for t in keys] for s in keys}  # fmt: skip
        sections.append(
            export.table(
                f"Steered {word}: replies showing each kind",
                takeaway=said,
                read="A row is the kind whose neurons are steered, a column the kind whose held-out messages the "
                "model replies to. A cell is the share of replies the judges say show the column's kind, with its "
                "95% interval over messages.",
                columns=[export.column(t, "percent") for t in keys],
                rows=rows,
            )
        )
    first = {label: set(found[key]["first"]) for label, key in keys.items()}
    common = {(a, b): len(first[a] & first[b]) / k for a, b in pairs}
    (a, b), most = max(common.items(), key=lambda item: item[1])
    shared = (
        f"Two kinds share {say(mean(list(common.values())), 'percent')} of their {say(k, 'count')} neurons ranked "
        f"first on average; the closest two, {a[0].lower() + a[1:]} and {b[0].lower() + b[1:]}, "
        f"{say(most, 'percent')}."
    )
    sections.append(
        export.table(
            "Neurons two kinds have in common",
            takeaway=shared,
            read=f"A row and a column are two kinds; a cell is the share of the {say(k, 'count')} neurons ranked "
            "first for one that are also ranked first for the other.",
            columns=[export.column(t, "percent") for t in keys],
            rows={s: [None if s == t else common[s, t] for t in keys] for s in keys},
        )
    )
    model = next(iter(kinds.values()))[1].model
    return export.view(model, f"Do the kinds of {behaviour} share their neurons?", [*findings, shared], sections)
