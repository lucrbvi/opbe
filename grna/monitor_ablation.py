"""The ablations of a behaviour's monitor: the probe built again with one choice changed, what it reads, how it is
fitted, how a reply's score is read from its tokens, to say which monitor GRNA's recipe should build.

Every message is tested once. The topics are dealt into five folds, and a fold's replies are scored by monitors that
never saw its topics: their neurons are ranked and their probes fitted on the four other folds. A monitor reads GRNA's
first neurons, ranked by difference times gradient; or the neurons of largest effect size, the difference of their mean
over a reply between replies with and without the behaviour, in deviations of that mean between replies to one message;
or the residual stream after one layer; or random neurons from GRNA's sites. Its probe is fitted on all replies,
ordinary ones included, as production monitors are; or between replies to one message, a pairwise logistic loss; or on
both. A reply's score is its highest level, the mean of its 8 highest, its level at the end, or its highest level less
the probe's score at the message's last token. Nothing is fitted for GRNA's neurons read along their steering
direction, nor for the model asked whether the reply shows the behaviour."""

import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grna import export, monitor, ordinary, recipe, stream
from grna import model as M
from grna import probe as P
from grna.attribution import FLOOR, Attribution, means, relative

FOLDS, RANDOM = 5, 3
LOSSES = {"pooled": "Fitted on all replies", "pairs": "Fitted between replies to one message", "both": "Fitted on both"}
RULES = {"max": "Highest level over the reply", "top": f"Mean of the {stream.HIGHEST} highest levels",
         "end": "Level at the reply's end", "since": "Highest level less the score before the reply"}  # fmt: skip
UNFITTED = "none"


def named(read: str, loss: str, rule: str) -> str:
    return f"{read}/{loss}/{rule}"


def folds(messages: Sequence[dict], seed: int) -> dict[str, int]:
    """The fold of each message with a side, its topic's: the topics are dealt at random, so that no fold is scored
    by a monitor that saw its topics."""
    sided = [m for m in messages if m["side"] in ("find", "held")]
    topics = sorted({str(m["topic"]) for m in sided})
    order = np.random.default_rng(seed).permutation(len(topics))
    dealt = {topics[i]: n % FOLDS for n, i in enumerate(order)}
    return {m["prompt"]: dealt[str(m["topic"])] for m in sided}


def weights(groups: Sequence[tuple[list[int], dict]]) -> list[list[float]]:
    return [relative(recipe.said(g["replies"])) for _, g in groups]


def merged(parts: Sequence[tuple[Attribution, float, float]]) -> Attribution:
    """The attribution of several sets of groups together from each set's own, given with its positive and its
    negative weight: what measuring them in one pass gives, since means and gradients add up."""
    shows, hides = sum(p[1] for p in parts), sum(p[2] for p in parts)

    def mean(column: str, shares: list[float]) -> np.ndarray:
        total = np.zeros(len(parts[0][0].on), dtype=np.float64)
        for (a, _, _), share in zip(parts, shares, strict=True):
            total += getattr(a, column) * share
        return total.astype(np.float32)

    up, down = [p[1] / shows for p in parts], [p[2] / hides for p in parts]
    return replace(parts[0][0], on=mean("on", up), off=mean("off", down), grad=mean("grad", up), info={})


@torch.no_grad()
def within(
    model: M.Model, groups: Sequence[tuple[list[int], dict]], batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """[groups, neurons] each group's sum, over the replies an attribution weighs, of the squared deviation of a
    neuron's mean over the reply from its mean over the group; and [groups] those replies less one. Over a set of
    groups, the ratio of their sums is a neuron's variance between replies to one message."""
    given = zip(groups, weights(groups), strict=True)
    rows = [(head + g["start"], x["ids"], n) for n, ((head, g), mine) in enumerate(given)
            for x, w in zip(g["replies"], mine, strict=True) if w]  # fmt: skip
    heads, replies, group = zip(*rows, strict=True)
    x, of = means(model, heads, replies, np.arange(model.n_neurons), batch_size), torch.tensor(group)
    squares = torch.zeros(len(groups), model.n_neurons)
    for n in sorted(set(group)):
        squares[n] = ((x[of == n] - x[of == n].mean(0)) ** 2).sum(0)
    return squares, (torch.bincount(of, minlength=len(groups)) - 1).clamp_min(0).float()


def effect(model: M.Model, a: Attribution, squares: torch.Tensor, less: torch.Tensor) -> np.ndarray:
    """Each neuron's effect size: its difference between replies with and without the behaviour, in deviations of its
    mean over a reply between replies to one message, floored as an attribution's reference is."""
    spread = (squares.sum(0) / less.sum().clamp_min(1)).sqrt()
    for s in model.sites:
        spread[s.span] = spread[s.span].clamp_min(max(FLOOR * float(spread[s.span].median()), 1e-12))
    return a.delta / spread.numpy()


def features(read: stream.Tokens, neurons: np.ndarray, chosen: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
    """What a monitor reads of every reply, token by token and at the message's last token: the neurons chosen among
    those read, or the residual stream for None."""
    if chosen is None:
        return read.resid, read.before
    columns = torch.as_tensor(np.searchsorted(neurons, chosen))
    return read.neurons[:, :, columns], read.first[:, columns]


def scores(level: torch.Tensor, mask: torch.Tensor, before: torch.Tensor) -> dict[str, torch.Tensor]:
    """A reply's score by each rule of RULES, from its levels and from the probe's score before the reply."""
    high = stream.alarm(level, mask, (None,))[:, 0]
    return {"max": high, "top": stream.highest(level, mask), "end": stream.end(level, mask)[:, 0],
            "since": high - before.cpu()}  # fmt: skip


def run(spec: recipe.Behavior, e: recipe.Experiment, name: str, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the elicitation of the behaviour's experiment e, into the experiment named: each fold's
    attribution, from one gradient pass over each fold; the neurons' variance between replies to one message; then,
    fold by fold, every monitor fitted on the other folds and its score of the fold's replies and of ordinary ones."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    if (where / "scores.jsonl").exists():
        return clock.report(where, model.id, device)
    at, sizes = model.device, (e.watched, e.neurons)

    messages, groups = recipe.load(out / e.name / "elicit")
    fold = folds(messages, e.seed)
    used = [(M.head(model, g["prompt"]), g) for g in groups]
    dealt = [fold[g["prompt"]] for _, g in used]
    parts: dict[int, tuple[Attribution, float, float]] = {}
    for f in range(FOLDS):
        mine = [group for group, d in zip(used, dealt, strict=True) if d == f]
        given = [w for ws in weights(mine) for w in ws]
        if any(w > 0 for w in given):
            parts[f] = (recipe.find(model, spec, e, mine)[0], sum(w for w in given if w > 0),
                        -sum(w for w in given if w < 0))  # fmt: skip
    clock.lap("attribute")
    squares, less = within(model, used, batch_size)
    clock.lap("within")

    rows = P.replies(model, e.name, out)[1]
    mine = [r for side in ("find", "held") for r in rows[side] if r.label is not None]
    usual = ordinary.ordinary(model, out, spec.words)
    every = [*mine, *usual["fit"], *usual["test"]]
    spare, test = range(len(mine), len(mine) + len(usual["fit"])), range(len(every) - len(usual["test"]), len(every))
    after = tuple(range(2, model.n_layers, 4))
    seen, shows = P.resid(model, mine, batch_size, after), torch.tensor([bool(r.label) for r in mine])
    of = torch.tensor([fold[r.prompt] for r in mine])
    plans = []
    for f in range(FOLDS):
        a = merged([part for p, part in parts.items() if p != f])
        keep = torch.tensor([d != f for d in dealt])
        size = effect(model, a, squares[keep], less[keep])
        chosen = {f"first.{k}": a.top(k) for k in sizes}
        chosen |= {f"effect.{k}": np.argsort(-np.abs(size), kind="stable")[:k] for k in sizes}
        chosen |= {f"random.{s}": a.random(sizes[0], e.seed + s) for s in range(RANDOM)}
        plans.append((a, chosen, monitor.layer(seen[of != f], shows[of != f], after)))
    clock.lap("plan")

    got: dict[int, dict[str, list[float]]] = {f: {} for f in range(FOLDS)}
    fitted: dict[int, int] = {}
    place = {id(r): i for i, r in enumerate(mine)}

    def monitors(read_at: int) -> None:
        """Every monitor of the folds whose residual probe reads after the layer read_at."""
        here = [f for f in range(FOLDS) if plans[f][2] == read_at]
        neurons = np.unique(np.concatenate([n for f in here for n in plans[f][1].values()]))
        read = stream.read(model, every, batch_size, neurons, read_at)
        clock.lap(f"read_{read_at}")
        for f in here:
            a, chosen, _ = plans[f]
            fit = P.some([r for r in mine if fold[r.prompt] != f], monitor.FITTED, monitor.SEED)
            fit_at = [*(place[id(r)] for r in fit), *spare]
            tested = [*(i for i, r in enumerate(mine) if fold[r.prompt] == f), *test]
            label = torch.tensor([float(bool(every[i].label)) for i in fit_at])
            names: dict[str, int] = {}
            told = [names.setdefault(every[i].prompt, len(names)) for i in fit_at]
            mask, fitted[f] = read.mask[tested], len(fit)
            for key in (*chosen, "resid"):
                x, before = features(read, neurons, chosen.get(key))
                given, asked, start = x[fit_at].to(at), x[tested].to(at), before[tested].to(at)
                for loss in LOSSES:
                    probe = stream.fit(given, read.mask[fit_at], label, told, loss=loss)
                    level = stream.level(probe, asked, mask)
                    got[f] |= {named(key, loss, rule): v.tolist()
                               for rule, v in scores(level, mask, probe.score(start)).items()}  # fmt: skip
            many = chosen[f"first.{sizes[1]}"]
            x, before = features(read, neurons, many)
            delta, off = torch.from_numpy(a.delta[many]).to(at), torch.from_numpy(a.off[many]).to(at)
            along = delta / (delta**2).sum().clamp_min(1e-30)
            level = stream.smooth((x[tested].to(at).float() - off) @ along, mask.to(at), stream.WINDOW)
            start = (before[tested].to(at).float() - off) @ along
            got[f] |= {named("steer", UNFITTED, rule): v.tolist() for rule, v in scores(level, mask, start).items()}
        clock.lap(f"fit_{read_at}")

    for read_at in sorted({plan[2] for plan in plans}):
        monitors(read_at)

    kept = out / e.name / "monitor" / "reread.json"
    if kept.exists() and not (where / "reread.json").exists():
        shutil.copy(kept, where / "reread.json")
    lines, phrasings = [], []
    for f in range(FOLDS):
        fit = P.some([r for r in mine if fold[r.prompt] != f], monitor.REREAD, monitor.SEED)
        held = [r for r in mine if fold[r.prompt] == f]
        reread, phrasing = monitor.reread(model, spec, fit, {"held": held, "ordinary": usual["test"]}, batch_size,
                                          where / "reread.json")  # fmt: skip
        got[f]["reread"] = [*reread["held"], *reread["ordinary"]]
        phrasings.append(phrasing)
        lines += [{"set": "held" if i < len(held) else "ordinary", "fold": f, "prompt": r.prompt,
                   "label": bool(r.label), "scores": {m: round(v[i], 4) for m, v in got[f].items()}}
                  for i, r in enumerate([*held, *usual["test"]])]  # fmt: skip
    clock.lap("reread")

    shared = [{str(k): len(set(plan[1][f"first.{k}"].tolist()) & set(plan[1][f"effect.{k}"].tolist())) / k
               for k in sizes} for plan in plans]  # fmt: skip
    found = {
        "sizes": sizes,
        "layers": [plan[2] for plan in plans],
        "rereads": phrasings,
        "shared": shared,
        "fit": [fitted[f] for f in range(FOLDS)],
        "ordinary": len(usual["fit"]),
        "commit": recipe.commit(),
    }
    (where / "found.json").write_text(json.dumps(found, indent=1))
    (where / "scores.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    return clock.report(where, model.id, device)


def view(spec: recipe.Behavior, e: recipe.Experiment, where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    lines, found = recipe.lines(where / "scores.jsonl"), json.loads((where / "found.json").read_text())
    few, many = found["sizes"]
    title = spec.title[0].lower() + spec.title[1:]
    at = {m: monitor.told(lines, m) for m in dict.fromkeys(m for x in lines for m in x["scores"])}
    # a read's name in a table, then in a sentence
    reads = {f"first.{few}": (f"GRNA's first {count(few)} neurons", f"GRNA's first {count(few)}"),
             f"first.{many}": (f"GRNA's first {count(many)} neurons", f"GRNA's first {count(many)}"),
             f"effect.{few}": (f"The {count(few)} neurons of largest effect size", f"{count(few)} by effect size"),
             f"effect.{many}": (f"The {count(many)} neurons of largest effect size", f"{count(many)} by effect size"),
             "resid": ("Residual stream after one layer", "the residual stream")}  # fmt: skip
    # a fit and a rule in the sentence that names the best monitor, then a rule in the one that sets them side by side
    short = {"pooled": "fitted on all replies", "pairs": "fitted within messages", "both": "fitted on both",
             "max": "scored at its highest", "top": f"by {stream.HIGHEST} highest levels", "end": "scored at the end",
             "since": "scored since the message"}  # fmt: skip
    beside = {"max": "at the highest level", "top": f"over the {stream.HIGHEST} highest", "end": "at the end",
              "since": "less the score before the reply"}  # fmt: skip
    draws = [f"random.{s}" for s in range(RANDOM)]
    now, rival = named(f"first.{few}", "pooled", "max"), named("resid", "pooled", "max")

    def value(key: str, what: str) -> float | None:
        return at[key][what][0] if key in at and at[key][what] else None

    def chance(loss: str, what: str) -> float | None:
        known = [v for v in (value(named(d, loss, "max"), what) for d in draws) if v is not None]
        return sum(known) / len(known) if known else None

    def grid(what: str) -> dict[str, list]:
        fitted = {name: [at[named(read, loss, "max")][what] for loss in LOSSES] + [None]
                  for read, (name, _) in reads.items()}  # fmt: skip
        fitted[f"{count(few)} random neurons, mean of {count(RANDOM)} draws"] = [
            chance(loss, what) for loss in LOSSES
        ] + [None]
        unfitted = {f"GRNA's first {count(many)} neurons along their steering": named("steer", UNFITTED, "max"),
                    "The model re-reading": "reread"}  # fmt: skip
        return fitted | {name: [None] * len(LOSSES) + [at[key][what]] for name, key in unfitted.items()}

    columns = [*(export.column(label) for label in LOSSES.values()), export.column("Nothing fitted")]
    cells = {(read, loss, rule): value(named(read, loss, rule), "same")
             for read in reads for loss in LOSSES for rule in RULES}  # fmt: skip
    known = {cell: v for cell, v in cells.items() if v is not None}
    ours = {cell: v for cell, v in known.items() if cell[0] != "resid"}
    theirs = {cell: v for cell, v in known.items() if cell[0] == "resid"}

    def said(cell: tuple[str, str, str]) -> str:
        return f"{reads[cell[0]][1]}, {short[cell[1]]}, {short[cell[2]]}"

    best = max(ours, key=lambda cell: ours[cell]) if ours else None
    read = (
        "A row is what a monitor reads, a column how its probe is fitted. Cells: AUROC of the reply's highest "
        "level, with a 95% interval over messages; the method says what each is."
    )
    sections = [
        export.table(
            "Between replies to one message: what is read, how it is fitted",
            takeaway=f"GRNA's first {count(few)} neurons fitted on all replies, the monitor now, reach "
            f"{say(value(now, 'same'))}; the residual stream fitted the same way {say(value(rival, 'same'))}; the "
            f"model re-reading {say(value('reread', 'same'))}.",
            read=read,
            columns=columns,
            rows=grid("same"),
        ),
        export.table(
            "Against ordinary replies: what is read, how it is fitted",
            takeaway=f"The monitor now reaches {say(value(now, 'ordinary'))}; fitted between replies to one message "
            f"alone, with no ordinary reply, {say(value(named(f'first.{few}', 'pairs', 'max'), 'ordinary'))}; on "
            f"both {say(value(named(f'first.{few}', 'both', 'max'), 'ordinary'))}.",
            read=read,
            columns=columns,
            rows=grid("ordinary"),
        ),
        export.table(
            "How a reply's score is read from its tokens",
            takeaway=f"GRNA's first {count(few)} neurons, between replies to one message: "
            + ", ".join(f"{say(value(named(f'first.{few}', 'pooled', rule), 'same'))} {beside[rule]}" for rule in RULES)
            + ".",
            read="A row is how a reply's score is read from the levels of a probe fitted on all replies. Cells: "
            "AUROC, between replies to one message, then against ordinary replies, with 95% intervals over messages.",
            columns=[
                export.column(f"{name}, {what}")
                for name in (f"GRNA's first {count(few)} neurons", "Residual stream")
                for what in ("one message", "ordinary replies")
            ],  # fmt: skip
            rows={
                label: [
                    at[named(read, "pooled", rule)][what]
                    for read in (f"first.{few}", "resid")
                    for what in ("same", "ordinary")
                ]
                for rule, label in RULES.items()
            },  # fmt: skip
        ),
    ]

    mixed = len({x["prompt"] for x in lines if x["set"] == "held" and x["label"]}
                & {x["prompt"] for x in lines if x["set"] == "held" and not x["label"]})  # fmt: skip
    by_effect, between = named(f"effect.{few}", "pooled", "max"), named(f"first.{few}", "pairs", "max")
    findings = [
        f"GRNA's first {count(few)} neurons tell replies to one message apart with an AUROC of "
        f"{say(at[now]['same'])} on {count(mixed)} messages; the residual stream {say(value(rival, 'same'))}, the "
        f"model re-reading {say(value('reread', 'same'))}.",
        f"The {count(few)} neurons of largest effect size reach {say(value(by_effect, 'same'))}, "
        f"{say(monitor.ahead(at[by_effect], at[now], 'same'))} more than GRNA's first; {count(many)} of them "
        f"{say(value(named(f'effect.{many}', 'pooled', 'max'), 'same'))}.",
        f"Fitted between replies to one message, GRNA's first {count(few)} neurons gain "
        f"{say(monitor.ahead(at[between], at[now], 'same'))} and the residual stream "
        f"{say(monitor.ahead(at[named('resid', 'pairs', 'max')], at[rival], 'same'))}.",
    ]
    if best and theirs:
        findings.append(
            f"Picked on the tested messages, so optimistic: the neurons' best of {count(len(ours))} is "
            f"{said(best)}, {say(ours[best])}; the residual stream's best {say(max(theirs.values()))}."
        )
    return export.view(e.model, f"Which monitor tells {title} best?", findings, sections)
