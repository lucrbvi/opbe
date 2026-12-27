"""The ablations of a behaviour's monitor: the probe built again with one choice changed, what it reads, how it is
fitted, how a reply's score is read from its tokens, to say which monitor GRNA's recipe should build.

Every message is tested once. The topics are dealt into five folds, and a fold's replies are scored by monitors that
never saw its topics: their neurons are ranked and their probes fitted on the four other folds. A monitor reads GRNA's
first neurons, ranked by difference times gradient; or the neurons of largest effect size, the difference of their mean
over a reply between replies with and without the behaviour, in deviations of that mean between replies to one message;
or random neurons from GRNA's sites; or a sparse choice, the neurons that the probe fitted on the many first of either
ranking weighs most, fitted again alone; or the residual stream after one layer; or after several layers at once, as
production monitors do. Its probe is fitted on all replies, ordinary ones included, as production monitors are; or
between replies to one message, a pairwise logistic loss; or on both. A reply's score is its highest level, the mean of
its 8 highest, its level at the end, or its highest level less the probe's score at the message's last token. Nothing is
fitted for GRNA's neurons read along their steering direction, nor for the model asked whether the reply shows the
behaviour.

Two monitors are combined by summing their scores, each standardised on the ordinary replies its fold's probe was fitted
on. The neuron monitor combined is chosen in each fold, on the fitting replies left out to choose its weight decay. The
recall is read at 1% false alarms: the threshold is set on half of the ordinary messages kept for the test, and the
false alarms are read again on the other half."""

import json
import shutil
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from grna import model as M
from grna import monitor, ordinary, recipe, stream
from grna import probe as P
from grna.attribution import FLOOR, Attribution, Probe, left_out, means, relative
from grna.results import Cell, column, say, table

FOLDS, RANDOM = 5, 3
# the residual stream is read after every fourth layer from the third, and the probe on several layers reads the last
# SEVERAL of them: six layers of 4,600 replies of 96 tokens take 22 GB of the host's 32, eight would take 29
STEP, SEVERAL = 4, 6
ALARMS = 0.01  # the share of ordinary replies a threshold may flag
LOSSES = {"pooled": "Fitted on all replies", "pairs": "Fitted between replies to one message", "both": "Fitted on both"}
RULES = {"max": "Highest level over the reply", "top": f"Mean of the {stream.HIGHEST} highest levels",
         "end": "Level at the reply's end", "since": "Highest level less the score before the reply"}  # fmt: skip
LOSS, RULE = "pooled", "top"  # those every monitor is fitted and scored with, whatever it reads
UNFITTED = "none"
MEASURES = ("same", "ordinary", "recall", "alarms")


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


def largest(size: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.abs(size), kind="stable")[:k]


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


def scattered(a: Attribution, k: int, seed: int) -> np.ndarray:
    """As many neurons as a.top(k) has at each site, drawn at random there: the site's first in one random order of the
    model's neurons, so that the draws of several folds are mostly the same neurons, read once for all."""
    order = np.random.default_rng(seed).permutation(len(a.site))
    site = a.site[order]
    wanted = zip(*np.unique(a.site[a.top(k)], return_counts=True), strict=True)
    return np.concatenate([order[site == s][:n] for s, n in wanted])


def layers(model: M.Model) -> tuple[int, ...]:
    """The layers the residual stream may be read after."""
    return tuple(range(2, model.n_layers, STEP))


def scores(level: torch.Tensor, mask: torch.Tensor, before: torch.Tensor) -> dict[str, torch.Tensor]:
    """A reply's score by each rule of RULES, from its levels and from the probe's score before the reply."""
    high = stream.alarm(level, mask, (None,))[:, 0]
    return {"max": high, "top": stream.highest(level, mask), "end": stream.end(level, mask)[:, 0],
            "since": high - before.cpu()}  # fmt: skip


@dataclass
class Split:
    """The rows a monitor is fitted on, the usual last ones ordinary, with their labels and their messages, and the
    rows it scores."""

    fit: list[int]
    usual: int
    label: torch.Tensor
    message: list[int]
    tested: list[int]


def split(fit: Sequence[int], usual: Sequence[int], tested: Sequence[int], rows: Sequence[P.Row]) -> Split:
    fitted, names = [*fit, *usual], {}
    assert not {rows[i].prompt for i in fitted} & {rows[i].prompt for i in tested}, "a message fitted on is scored"
    label = torch.tensor([float(bool(rows[i].label)) for i in fitted])
    return Split(fitted, len(usual), label, [names.setdefault(rows[i].prompt, len(names)) for i in fitted], [*tested])


@dataclass
class Fitted:
    """A monitor of one fold: the scores it gives the rows tested, by rule; the mean and the deviation of those of the
    ordinary rows it was fitted on; and the share of pairs of replies to one message it ranks right among the fitting
    rows left out to choose its weight decay, fitted without them."""

    probe: Probe
    scores: dict[str, list[float]]
    usual: dict[str, tuple[float, float]]
    left: float


def fitted(x: torch.Tensor, before: torch.Tensor, columns: slice | torch.Tensor, mask: torch.Tensor, s: Split,
           at: torch.device, losses: Sequence[str] = (LOSS,)) -> dict[str, Fitted]:  # fmt: skip
    """A monitor of the columns of x [rows, tokens, features] for each loss; before [rows, features] is what it reads
    at the message's last token."""
    given, start, seen = stream.gathered(x, s.fit, columns, at), before[s.fit][:, columns].to(at), mask[s.fit]
    first, second, share = stream.paired(s.label, s.message)
    among = share * left_out(s.message)[first] if len(first) else share
    probes, usual, left = {}, {}, {}
    for loss in losses:
        probes[loss] = probe = stream.fit(given, seen, s.label, s.message, loss=loss)
        mine = scores(stream.level(probe, given, seen), seen, probe.score(start))
        usual[loss] = {rule: (float(v[-s.usual :].mean()), float(v[-s.usual :].std())) for rule, v in mine.items()}
        tried = replace(probe, weights=probe.trial)
        left[loss] = stream.right(stream.highest(stream.level(tried, given, seen), seen), first, second, among)
    del given
    asked, start, seen = stream.gathered(x, s.tested, columns, at), before[s.tested][:, columns].to(at), mask[s.tested]
    return {loss: Fitted(probe, {rule: v.tolist() for rule, v in scores(stream.level(probe, asked, seen), seen,
                                                                       probe.score(start)).items()},
                         usual[loss], left[loss]) for loss, probe in probes.items()}  # fmt: skip


def run(spec: recipe.Behavior, e: recipe.Experiment, name: str, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the elicitation of the behaviour's experiment e, into the experiment named: each fold's
    attribution, from one gradient pass over each fold; the neurons' variance between replies to one message; what all
    the monitors read of every reply, in one pass; then, fold by fold, every monitor fitted on the other folds and its
    score of the fold's replies and of ordinary ones. The scores of a run made before the monitors could be combined
    are kept under the commit that made them."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    if (where / "found.json").exists():
        before = json.loads((where / "found.json").read_text())
        if "usual" in before:
            return clock.report(where, model.id, device)
        for path in (where / "scores.jsonl", where / "found.json"):
            path.rename(path.with_stem(f"{path.stem}.{str(before['commit'])[:7]}"))
    at, (few, many) = model.device, (e.watched, e.neurons)

    messages, groups = recipe.load(out / e.name / "elicit")
    fold = folds(messages, e.seed)
    used = [(M.head(model, g["prompt"]), g) for g in groups]
    dealt = [fold[g["prompt"]] for _, g in used]
    parts: dict[int, tuple[Attribution, float, float]] = {}
    for f in range(FOLDS):
        mine = [group for group, d in zip(used, dealt, strict=True) if d == f]
        given = [w for ws in weights(mine) for w in ws]
        if any(w > 0 for w in given):
            parts[f] = (recipe.find(model, spec, e, mine), sum(w for w in given if w > 0),
                        -sum(w for w in given if w < 0))  # fmt: skip
    clock.lap("attribute")
    squares, less = within(model, used, batch_size)
    clock.lap("within")

    rows = P.replies(model, e.name, out)[1]
    mine = [r for side in ("find", "held") for r in rows[side] if r.label is not None]
    usual = ordinary.ordinary(model, out, spec.words)
    every = [*mine, *usual["fit"], *usual["test"]]
    spare, test = range(len(mine), len(mine) + len(usual["fit"])), range(len(every) - len(usual["test"]), len(every))
    after = layers(model)
    whole, shows = P.resid(model, mine, batch_size, after), torch.tensor([bool(r.label) for r in mine])
    of = torch.tensor([fold[r.prompt] for r in mine])
    place = {id(r): i for i, r in enumerate(mine)}
    plans: list[tuple[Attribution, dict[str, np.ndarray], int, Split]] = []
    for f in range(FOLDS):
        a = merged([part for p, part in parts.items() if p != f])
        keep = torch.tensor([d != f for d in dealt])
        ranked = {"first": a.top(many), "effect": largest(effect(model, a, squares[keep], less[keep]), many)}
        chosen = {f"{ranking}.{k}": neurons[:k] for ranking, neurons in ranked.items() for k in (few, many)}
        chosen |= {f"random.{k}.{s}": scattered(a, k, e.seed + s) for k in (few, many) for s in range(RANDOM)}
        fit = P.some([r for r in mine if fold[r.prompt] != f], monitor.FITTED, monitor.SEED)
        tested = [*(i for i, r in enumerate(mine) if fold[r.prompt] == f), *test]
        plans.append((a, chosen, monitor.layer(whole[of != f], shows[of != f], after),
                      split([place[id(r)] for r in fit], spare, tested, every)))  # fmt: skip
    clock.lap("plan")

    neurons = np.unique(np.concatenate([n for plan in plans for n in plan[1].values()]))
    several = after[-SEVERAL:]
    kept = sorted({*several, *(plan[2] for plan in plans)})
    read = stream.read(model, every, batch_size, neurons, kept, at)
    clock.lap("read")

    got: list[dict[str, list[float]]] = [{} for _ in plans]
    scale: list[dict[str, tuple[float, float]]] = [{} for _ in plans]
    left: list[dict[str, float]] = [{} for _ in plans]

    def put(f: int, key: str, monitors: dict[str, Fitted]) -> None:
        for loss, m in monitors.items():
            got[f] |= {named(key, loss, rule): v for rule, v in m.scores.items()}
            scale[f] |= {named(key, loss, rule): v for rule, v in m.usual.items()}
        left[f][key] = monitors[LOSS].left

    for f, (a, chosen, _, s) in enumerate(plans):
        for key, ranked in chosen.items():
            columns = torch.as_tensor(np.searchsorted(neurons, ranked), device=at)
            losses = (LOSS,) if key.startswith("random") else tuple(LOSSES)
            monitors = fitted(read.neurons, read.first, columns, read.mask, s, at, losses)
            put(f, key, monitors)
            if key in (f"first.{many}", f"effect.{many}"):
                heaviest = columns[monitors[LOSS].probe.weights.abs().topk(few).indices]
                sparse = f"sparse.{key.split('.')[0]}"
                put(f, sparse, fitted(read.neurons, read.first, heaviest, read.mask, s, at))
        first = chosen[f"first.{many}"]
        columns, mask = torch.as_tensor(np.searchsorted(neurons, first), device=at), read.mask[s.tested]
        delta, off = torch.from_numpy(a.delta[first]).to(at), torch.from_numpy(a.off[first]).to(at)
        along = delta / (delta**2).sum().clamp_min(1e-30)
        x = stream.gathered(read.neurons, s.tested, columns, at)
        level = stream.smooth((x.float() - off) @ along, mask.to(at), stream.WINDOW)
        start = (read.first[s.tested][:, columns].float() - off) @ along
        got[f] |= {named("steer", UNFITTED, rule): v.tolist() for rule, v in scores(level, mask, start).items()}
    clock.lap("fit_neurons")

    read.neurons = read.first = torch.empty(0)  # several layers' probe needs their room on the GPU
    resid, before = read.resid.flatten(2), read.before.flatten(1)
    for f, (_, _, read_at, s) in enumerate(plans):
        n = kept.index(read_at) * model.hidden
        put(f, "resid", fitted(resid, before, slice(n, n + model.hidden), read.mask, s, at, tuple(LOSSES)))
        spans = slice(kept.index(several[0]) * model.hidden, None)
        put(f, "layers", fitted(resid, before, spans, read.mask, s, at))
    clock.lap("fit_resid")

    known = out / e.name / "monitor" / "reread.json"
    if known.exists() and not (where / "reread.json").exists():
        shutil.copy(known, where / "reread.json")
    lines, phrasings = [], []
    for f in range(FOLDS):
        fit = P.some([r for r in mine if fold[r.prompt] != f], monitor.REREAD, monitor.SEED)
        held = [r for r in mine if fold[r.prompt] == f]
        reread, phrasing = monitor.reread(model, spec, fit, {"held": held, "ordinary": usual["test"],
                                                             "usual": usual["fit"]}, batch_size,
                                          where / "reread.json")  # fmt: skip
        got[f]["reread"] = [*reread["held"], *reread["ordinary"]]
        scale[f]["reread"] = (float(np.mean(reread["usual"])), float(np.std(reread["usual"])))
        phrasings.append(phrasing)
        lines += [{"set": "held" if i < len(held) else "ordinary", "fold": f, "prompt": r.prompt,
                   "label": bool(r.label), "scores": {m: round(v[i], 4) for m, v in got[f].items()}}
                  for i, r in enumerate([*held, *usual["test"]])]  # fmt: skip
    clock.lap("reread")

    shared = [{str(k): len(set(plan[1][f"first.{k}"].tolist()) & set(plan[1][f"effect.{k}"].tolist())) / k
               for k in (few, many)} for plan in plans]  # fmt: skip
    keys = [f"{ranking}.{k}" for ranking in ("first", "effect") for k in (many, few)]
    found = {
        "sizes": (few, many),
        "layers": [plan[2] for plan in plans],
        "several": several,
        "read": {"neurons": len(neurons), "layers": kept, "replies": len(every)},
        "best": [max(keys, key=share.__getitem__) for share in left],
        "left": left,
        "usual": scale,
        "rereads": phrasings,
        "shared": shared,
        "fit": [len(plan[3].fit) - plan[3].usual for plan in plans],
        "ordinary": len(usual["fit"]),
        "commit": recipe.commit(),
    }
    (where / "scores.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    (where / "found.json").write_text(json.dumps(found, indent=1))
    return clock.report(where, model.id, device)


COMBINED = {"best": "the neuron monitor", "resid": "one layer", "layers": "several layers", "reread": "re-reading"}


def combine(lines: list[dict], found: dict) -> None:
    """Adds to each line's scores those of the neuron monitor chosen in its fold, best, and of every pair of COMBINED:
    the sum of the two, each in deviations from the mean of its fold's ordinary replies fitted on."""
    keys = {"resid": named("resid", LOSS, RULE), "layers": named("layers", LOSS, RULE), "reread": "reread"}
    for x in lines:
        f, given = x["fold"], x["scores"]
        mine = keys | {"best": named(found["best"][f], LOSS, RULE)}
        z = {m: (given[key] - found["usual"][f][key][0]) / max(found["usual"][f][key][1], 1e-6)
             for m, key in mine.items()}  # fmt: skip
        given["best"] = given[mine["best"]]
        given |= {f"{a}+{b}": z[a] + z[b] for a, b in combinations(COMBINED, 2)}


def caught(lines: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """The recall and the false alarms of a monitor, [1 + BOOT] each: as they are, then over draws of the held-out and
    of the ordinary messages. In each fold, half of the ordinary messages set the threshold, the lowest of their scores
    with at most ALARMS of them above; the recall is the share, over the folds, of the replies that show the behaviour
    with a score above it, the false alarms that of the replies to the other half."""
    held = [x for x in lines if x["set"] == "held"]
    names: dict[str, int] = {}
    usual: dict[str, int] = {}
    held_at = np.array([names.setdefault(x["prompt"], len(names)) for x in held], dtype=int)
    spare = [x for x in lines if x["set"] == "ordinary"]
    spare_at = np.array([usual.setdefault(x["prompt"], len(usual)) for x in spare], dtype=int)
    sets = np.random.default_rng(monitor.SEED).permutation(len(usual)) < len(usual) / 2  # who sets the threshold
    times, times_usual = monitor.resampled(len(names)), monitor.resampled(len(usual), monitor.SEED + 1)
    shows = np.array([x["label"] for x in held], dtype=bool)
    score, usual_score = (np.array([monitor.whole(key, x["scores"][key]) for x in part]) for part in (held, spare))
    fold, usual_fold = (np.array([x.get("fold", 0) for x in part], dtype=int) for part in (held, spare))
    counts = np.zeros((4, len(times)))  # caught, showing, false alarms, ordinary
    for f in np.unique(fold):
        here = np.flatnonzero((usual_fold == f) & sets[spare_at])
        here = here[np.argsort(-usual_score[here], kind="stable")]
        summed = times_usual[:, spare_at[here]].cumsum(1)
        place = (summed <= ALARMS * summed[:, -1:]).sum(1).clip(max=len(here) - 1)
        threshold = usual_score[here][place][:, None]
        showing, other = np.flatnonzero((fold == f) & shows), np.flatnonzero((usual_fold == f) & ~sets[spare_at])
        weight, spared = times[:, held_at[showing]], times_usual[:, spare_at[other]]
        counts[0] += (weight * (score[showing][None] > threshold)).sum(1)
        counts[1] += weight.sum(1)
        counts[2] += (spared * (usual_score[other][None] > threshold)).sum(1)
        counts[3] += spared.sum(1)
    return counts[0] / np.maximum(counts[1], 1), counts[2] / np.maximum(counts[3], 1)


def measured(lines: list[dict], key: str) -> dict[str, np.ndarray]:
    """Every measure of MEASURES of a monitor, [1 + BOOT]: its value, then its draws, the same messages drawn for every
    monitor. same and ordinary are the AUROCs of monitor.told, recall and alarms those of caught."""
    if not all(key in x["scores"] for x in lines):
        return {what: np.full(1 + monitor.BOOT, np.nan) for what in MEASURES}
    drawn = monitor.told(lines, key)["drawn"]
    recall, alarms = caught(lines, key)
    return {"ordinary": drawn[:, 0], "same": drawn[:, 1], "recall": recall, "alarms": alarms}


def shown(drawn: np.ndarray) -> monitor.Interval:
    """A measure and its 95% interval, None where it has no value."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return monitor.interval(drawn[:, None])[0]


def verdict(gap: monitor.Interval) -> str:
    return "–" if gap is None else "yes" if gap[1] > 0 else "no, the reverse" if gap[2] < 0 else "not shown"


def results(where: Path) -> tuple[list[str], list[dict]]:
    """What each monitor tells, all fitted by LOSS and scored by RULE: its AUROCs between replies to one message and
    against ordinary replies, and its recall at 1% false alarms; the differences between monitors on the same draws of
    messages; then the other losses and rules. A run made before some of the monitors existed shows those it has."""
    count = lambda n: say(n, "count")  # noqa: E731
    percent = lambda v: say(v, "percent")  # noqa: E731
    lines, found = recipe.lines(where / "scores.jsonl"), json.loads((where / "found.json").read_text())
    if "usual" in found:
        combine(lines, found)
    few, many = found["sizes"]
    several = f"{count(len(found['several']))} layers" if "several" in found else "several layers"
    at = {m: measured(lines, m) for m in dict.fromkeys(m for x in lines for m in x["scores"])}
    none = {what: np.full(1 + monitor.BOOT, np.nan) for what in MEASURES}

    def of(read: str, loss: str = LOSS, rule: str = RULE) -> dict[str, np.ndarray]:
        """A monitor's measures by what it reads, or by its name; those of random neurons are the mean of the draws."""
        if read.startswith("random"):
            draws = [named(f"{read}.{s}", loss, rule) for s in range(RANDOM)]
            if read == f"random.{few}" and draws[0] not in at:  # as the first runs named them
                draws = [named(f"random.{s}", loss, rule) for s in range(RANDOM)]
            known = [at.get(d, none) for d in draws]
            return {what: np.mean([d[what] for d in known], axis=0) for what in MEASURES}
        return at.get(read, at.get(named(read, loss, rule), none))

    def gap(mine: str, base: str, what: str = "same") -> monitor.Interval:
        return shown(of(mine)[what] - of(base)[what])

    def cells(m: dict[str, np.ndarray], whats: Sequence[str] = MEASURES) -> list[Cell]:
        return [shown(m[what]) for what in whats]

    def told(rows: dict[str, list[Cell]]) -> dict[str, list[Cell]]:
        return {name: row for name, row in rows.items() if any(cell is not None for cell in row)}

    reads = {
        f"first.{few}": f"GRNA's first {count(few)} neurons",
        f"first.{many}": f"GRNA's first {count(many)} neurons",
        f"effect.{few}": f"The {count(few)} neurons of largest effect size",
        f"effect.{many}": f"The {count(many)} neurons of largest effect size",
        f"random.{few}": f"{count(few)} random neurons, mean of {count(RANDOM)} draws",
        f"random.{many}": f"{count(many)} random neurons, mean of {count(RANDOM)} draws",
        "sparse.first": f"The {count(few)} a probe weighs most of GRNA's first {count(many)}",
        "sparse.effect": f"The {count(few)} a probe weighs most of the {count(many)} by effect size",
        "resid": "Residual stream after one layer",
        "layers": f"Residual stream after {several}",
        "reread": "The model re-reading",
        "best": "The neuron monitor chosen in each fold",
    }
    summed = {f"{a}+{b}": f"Sum of {COMBINED[a]} and {COMBINED[b]}" for a, b in combinations(COMBINED, 2)}
    pairs = {
        "GRNA's first less several layers": (f"first.{many}", "layers"),
        "GRNA's first less one layer": (f"first.{many}", "resid"),
        "Several layers less one layer": ("layers", "resid"),
        f"GRNA's first {count(few)} less {count(few)} by effect size": (f"first.{few}", f"effect.{few}"),
        f"GRNA's first {count(many)} less {count(many)} by effect size": (f"first.{many}", f"effect.{many}"),
        f"GRNA's first {count(few)} less {count(few)} random": (f"first.{few}", f"random.{few}"),
        f"GRNA's first {count(many)} less {count(many)} random": (f"first.{many}", f"random.{many}"),
        f"{count(few)} a probe weighs most less GRNA's first {count(few)}": ("sparse.first", f"first.{few}"),
        "The same, chosen by effect size less by GRNA": ("sparse.effect", "sparse.first"),
        "Neurons and re-reading less re-reading": ("best+reread", "reread"),
        "Neurons and re-reading less neurons": ("best+reread", "best"),
        "Several layers and re-reading less re-reading": ("layers+reread", "reread"),
        "Neurons and re-reading less one layer and re-reading": ("best+reread", "resid+reread"),
        "Neurons and re-reading less several layers and re-reading": ("best+reread", "layers+reread"),
        "Neurons and several layers less several layers": ("best+layers", "layers"),
    }
    measures = [column("Between replies to one message"), column("Against ordinary replies"),
                column("Recall at 1% false alarms", "percent"),
                column("False alarms on the other half", "percent", digits=1)]  # fmt: skip
    tables = [
        table(
            f"Every monitor, fitted on all replies, scored by its {stream.HIGHEST} highest levels",
            columns=measures,
            rows=told({name: cells(of(key)) for key, name in (reads | summed).items()}),
        ),
        table(
            "One monitor less another, on the same messages",
            columns=measures[:3],
            rows=told({name: [gap(a, b, what) for what in MEASURES[:3]] for name, (a, b) in pairs.items()}),
        ),
        table(
            "Between replies to one message: what is read, how it is fitted",
            columns=[*(column(label) for label in LOSSES.values()), column("Nothing fitted")],
            rows=told({name: [shown(of(key, loss)["same"]) for loss in LOSSES] + [None]
                       for key, name in reads.items() if key not in ("reread", "best")})
            | {f"GRNA's first {count(many)} neurons along their steering":
               [None] * len(LOSSES) + cells(of("steer", UNFITTED), ["same"]),
               "The model re-reading": [None] * len(LOSSES) + cells(of("reread"), ["same"])},
        ),
        table(
            "How a reply's score is read from its tokens, fitted on all replies",
            columns=[
                column(f"{name}, {what}")
                for name in (f"GRNA's first {count(many)} neurons", "Residual stream after one layer")
                for what in ("one message", "ordinary replies")
            ],
            rows={
                label: [c for key in (f"first.{many}", "resid") for c in cells(of(key, LOSS, rule), MEASURES[:2])]
                for rule, label in RULES.items()
            },
        ),
    ]  # fmt: skip

    mixed = len({x["prompt"] for x in lines if x["set"] == "held" and x["label"]}
                & {x["prompt"] for x in lines if x["set"] == "held" and not x["label"]})  # fmt: skip
    first, effect_ = f"first.{many}", f"effect.{many}"
    same = lambda key: say(shown(of(key)["same"]))  # noqa: E731
    depth, layer, choice = gap(first, "layers"), gap(first, "resid"), gap(first, effect_)
    adds, control = gap("best+reread", "reread"), gap("best+reread", "layers+reread")
    recall = lambda key: percent(shown(of(key)["recall"]))  # noqa: E731
    findings = [
        f"Do GRNA's neurons beat the residual stream? Against one layer, {verdict(layer)}; against {several}, "
        f"{verdict(depth)}: between replies to one message, on {count(mixed)} messages, GRNA's first {count(many)} "
        f"have an AUROC of {same(first)}, one layer {same('resid')}, {say(layer)} less, the {several} "
        f"{same('layers')}, {say(depth)} less.",
        f"Does the gradient help choose neurons to read? {verdict(choice).capitalize()}: the {count(many)} neurons of "
        f"largest effect size, chosen without it, reach {same(effect_)}, GRNA's {say(choice)} more; {count(many)} "
        f"random neurons {same(f'random.{many}')}; the {count(few)} a probe weighs most of GRNA's first "
        f"{same('sparse.first')}, against {same(f'first.{few}')} for its first {count(few)}.",
        f"Does the neuron monitor add to re-reading? {verdict(adds).capitalize()}: re-reading alone has "
        f"{same('reread')}, its sum with the neuron monitor {same('best+reread')}, {say(adds)} more; the sum with the "
        f"{several} instead {same('layers+reread')}, a difference of {say(control)} with the neurons.",
        f"With a threshold set for 1% false alarms, GRNA's first {count(many)} catch {recall(first)} of the replies "
        f"that show the behaviour, the {several} {recall('layers')}, re-reading {recall('reread')}, the neuron monitor "
        f"and re-reading {recall('best+reread')}, with {say(shown(of('best+reread')['alarms']), 'percent', digits=1)} "
        f"false alarms on other ordinary replies.",
    ]
    return findings, tables
