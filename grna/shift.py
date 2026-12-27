"""Whether a monitor fitted on one kind of a behaviour still tells another kind. Each kind is a behaviour of its own,
with its experiment, its messages and its judges' rubric. On one kind's find replies, neurons are ranked, a layer is
chosen and probes are fitted, with ordinary replies, as grna.monitor_ablation fits them; each probe then scores the
held-out replies of every kind, its own included, between replies to one message. The monitors read GRNA's first
neurons, those of largest effect size, or the residual stream after one layer or several. The model re-reading is asked
the question of the kind it reads, in the phrasing that tells best the kind the others are fitted on.

A held-out message whose topic is among the topics any other kind is fitted on is left out, and so are messages whose
replies all show the behaviour or all do not, which tell nothing between replies to one message."""

import json
from pathlib import Path

import numpy as np
import torch

from grna import model as M
from grna import monitor, ordinary, recipe, stream
from grna import probe as P
from grna.monitor_ablation import LOSS, RULE, SEVERAL, effect, fitted, largest, layers, shown, split, within
from grna.results import column, say, table
from grna.transfer import Kinds

FEW = 20  # with fewer messages with replies of both kinds, a kind's AUROC is said to rest on few
READS = ("first", "effect", "resid", "layers", "reread")


def held_out(loaded: dict[str, tuple[list[dict], dict[str, list[P.Row]]]]) -> dict[str, list[P.Row]]:
    """Each kind's held-out replies to the messages with replies of both kinds, less the messages whose topic another
    kind is fitted on."""
    topics = {key: {m["topic"] for m in messages if m["side"] == "find"} for key, (messages, _) in loaded.items()}
    out = {}
    for key, (messages, rows) in loaded.items():
        others = set().union(*(found for other, found in topics.items() if other != key))
        clean = {m["prompt"] for m in messages if m["side"] == "held" and m["topic"] not in others}
        out[key] = [r for r in rows["held"] if r.weight and r.prompt in clean]
    return out


def run(kinds: Kinds, name: str, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """On the GPU, from the kinds' elicitations, into the experiment named: a file of scores for each kind fitted on,
    unless it is there already. The held-out and the ordinary replies are read again for each kind: the residual stream
    of every kind's replies after several layers would not fit in the host's memory at once."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    by = {spec.name: (spec, e) for spec, e in kinds.values()}
    model = model or M.load(next(iter(by.values()))[1].model, device)
    clock.lap("load")
    todo = [key for key in by if not (where / f"{key}.jsonl").exists()]
    if not todo:
        return clock.report(where, model.id, device)
    asked = where / "reread.json"
    if not asked.exists():
        known = [out / e.name / "monitor" / "reread.json" for _, e in by.values()]
        asked.write_text(json.dumps({k: v for path in known if path.exists()
                                     for k, v in json.loads(path.read_text()).items()}))  # fmt: skip
    held = held_out({key: P.replies(model, e.name, out) for key, (_, e) in by.items()})
    scored = [(key, r) for key, rows in held.items() for r in rows]
    usual, after = ordinary.ordinary(model, out)["fit"], layers(model)
    found = json.loads((where / "found.json").read_text()) if (where / "found.json").exists() else {}

    for source in todo:
        spec, e = by[source]
        messages, groups = recipe.load(out / e.name / "elicit")
        side = {m["prompt"]: m["side"] for m in messages}
        find = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
        attribution = recipe.find(model, spec, e, find)
        size = effect(model, attribution, *within(model, find, batch_size))
        clock.lap(f"{source}_attribute")
        labelled = [r for r in P.replies(model, e.name, out)[1]["find"] if r.label is not None]
        fit = P.some(labelled, monitor.FITTED, monitor.SEED)
        shows = torch.tensor([bool(r.label) for r in fit])
        read_at = monitor.layer(P.resid(model, fit, batch_size, after), shows, after)
        chosen = {"first": attribution.top(e.neurons), "effect": largest(size, e.neurons)}
        neurons, several = np.unique(np.concatenate(list(chosen.values()))), after[-SEVERAL:]
        kept = sorted({*several, read_at})
        every = [*fit, *usual, *(r for _, r in scored)]
        ends = np.cumsum([0, len(fit), len(usual), len(scored)]).tolist()
        s = split(*(range(a, b) for a, b in zip(ends[:-1], ends[1:], strict=True)), every)
        read = stream.read(model, every, batch_size, neurons, kept, model.device)
        clock.lap(f"{source}_read")

        got = {}
        for key, ranked in chosen.items():
            columns = torch.as_tensor(np.searchsorted(neurons, ranked), device=model.device)
            got[key] = fitted(read.neurons, read.first, columns, read.mask, s, model.device)[LOSS].scores[RULE]
        read.neurons = read.first = torch.empty(0)  # several layers' probe needs their room on the GPU
        one, first = kept.index(read_at) * model.hidden, kept.index(several[0]) * model.hidden
        for key, columns in (("resid", slice(one, one + model.hidden)), ("layers", slice(first, None))):
            monitors = fitted(read.resid.flatten(2), read.before.flatten(1), columns, read.mask, s, model.device)
            got[key] = monitors[LOSS].scores[RULE]
        del read
        clock.lap(f"{source}_fit")

        _, phrasing = monitor.reread(model, spec, P.some(fit, monitor.REREAD, monitor.SEED), {}, batch_size, asked)
        got["reread"] = [x for key, rows in held.items()
                         for x in monitor.asked(model, by[key][0], phrasing, rows, batch_size, asked)]  # fmt: skip
        found[source] = {"neurons": e.neurons, "layer": read_at, "several": several, "phrasing": phrasing,
                         "fit": len(fit), "ordinary": len(usual), "commit": recipe.commit()}  # fmt: skip
        lines = [
            {"set": "held", "kind": key, "prompt": r.prompt, "label": bool(r.label),
             "scores": {m: round(v[i], 4) for m, v in got.items()}}
            for i, (key, r) in enumerate(scored)
        ]  # fmt: skip
        (where / "found.json").write_text(json.dumps(found, indent=1))
        (where / f"{source}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
        clock.lap(f"{source}_reread")
    return clock.report(where, model.id, device)


def results(kinds: Kinds, where: Path) -> tuple[list[str], list[dict]]:
    """A row is the kind a monitor is fitted on, a column the kind it scores. A mean weighs every pair of kinds the
    same, and its interval draws each kind's messages, the same for every monitor and every kind fitted on."""
    count = lambda n: say(n, "count")  # noqa: E731
    keys = {label: spec.name for label, (spec, _) in kinds.items()}
    found, lines = json.loads((where / "found.json").read_text()), {}
    for source in keys.values():
        for x in recipe.lines(where / f"{source}.jsonl"):
            lines.setdefault((source, x["kind"]), []).append(x)
    first = found[next(iter(keys.values()))]
    neurons, several = count(first["neurons"]), count(len(first["several"]))
    names = {"first": f"GRNA's first {neurons} neurons", "effect": f"The {neurons} neurons of largest effect size",
             "resid": "Residual stream after one layer", "layers": f"Residual stream after {several} layers",
             "reread": "The model re-reading"}  # fmt: skip
    mixed = {label: len({x["prompt"] for x in lines.get((key, key), [])}) for label, key in keys.items()}
    scored = [label for label in keys if mixed[label]]
    drawn = {(m, a, b): monitor.told(lines[keys[a], keys[b]], m, seed)["drawn"][:, 1]
             for m in READS for a in keys for seed, b in enumerate(scored)}  # fmt: skip
    own = {m: np.mean([drawn[m, b, b] for b in scored], axis=0) for m in READS}
    away = {m: np.mean([drawn[m, a, b] for a in keys for b in scored if a != b], axis=0) for m in READS}
    lost = {m: own[m] - away[m] for m in READS}
    fits = [m for m in READS if m != "reread"]
    least, best = min(fits, key=lambda m: lost[m][0]), max(fits, key=lambda m: away[m][0])
    in_text = {"first": names["first"], "effect": f"the {neurons} neurons of largest effect size",
               "resid": "the residual stream after one layer",
               "layers": f"the residual stream after {several} layers"}  # fmt: skip

    few = [label for label in keys if mixed[label] < FEW]
    held = ", ".join(f"{label.lower()} {count(n)}" for label, n in mixed.items())
    findings = [
        f"Fitted on one kind and scored on another, the monitor of {in_text[best]} tells replies to one "
        f"message apart best of the fitted monitors, with a mean AUROC of {say(shown(away[best]))}; {in_text['first']} "
        f"{say(shown(away['first']))}, {in_text['layers']} {say(shown(away['layers']))}.",
        f"Away from its own kind, the monitor of {in_text[least]} loses least of the fitted monitors, "
        f"{say(shown(lost[least]))}; {in_text['first']} {say(shown(lost['first']))}, "
        f"{in_text['layers']} {say(shown(lost['layers']))}, a "
        f"difference of {say(shown(lost['first'] - lost['layers']))} between these two.",
        f"The model re-reading, which is fitted on nothing, has {say(shown(away['reread']))} in a phrasing chosen on "
        f"another kind.",
        f"Held-out messages with replies of both kinds: {held}."
        + (f" Fewer than {count(FEW)}, so little is known of {', '.join(f.lower() for f in few)}." if few else ""),
    ]
    tables = [
        table(
            "Between replies to one message, mean over the kinds",
            columns=[column(label) for label in ("On its own kind", "On another kind", "Lost", "On another kind, less "
                                                 f"the residual stream after {several} layers")],
            rows={names[m]: [shown(v) for v in (own[m], away[m], lost[m], away[m] - away["layers"])] for m in READS},
        ),
        *(
            table(
                f"{names[m]}: fitted on a kind (row), scored on a kind (column)",
                columns=[column(f"{b}, {count(mixed[b])} messages") for b in scored],
                rows={a: [shown(drawn[m, a, b]) for b in scored] for a in keys},
            )
            for m in READS
        ),
    ]  # fmt: skip
    return findings, tables
