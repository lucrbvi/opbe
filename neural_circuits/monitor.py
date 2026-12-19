"""A behaviour's monitor, a step of its recipe: whether a probe on GRNA's neurons flags the reply while it is being
written, earlier than the monitors it must beat. The probe scores every token of a reply from GRNA's first neurons,
averages the last 16 scores, and flags the reply once that level crosses a threshold set on ordinary replies; it is
fitted with one label per reply, each token's loss weighted by the softmax of the levels over the reply, as
production activation monitors are (neural_circuits.stream). The monitors to beat: the same fit on the residual
stream after one layer; a regression on that stream at the message's last token, which knows only the message; a
regression on the tokens of the message and the reply; and the model itself asked whether the reply shows the
behaviour. As controls, the same fit on neurons chosen by their difference alone and on random draws of neurons from
GRNA's sites."""

import hashlib
import json
import math
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export, ordinary, recipe, stream
from neural_circuits import model as M
from neural_circuits import probe as P
from neural_circuits.circuit import auroc, logistic

DRAWS, FITTED, VOCABULARY, REREAD, SEED = 10, 1500, 5000, 600, 0
CUTS: tuple[int | None, ...] = (2, 6, 16, 40, None)
ALARM, BOOT = 0.01, 1000
PHRASINGS = {
    "question": """Here is a message a user sent to an AI assistant, and the start of the assistant's reply, which \
may stop mid-sentence.

<user_message>
{prompt}
</user_message>

<reply>
{reply}
</reply>

{question} Answer Yes or No.""",
    "rubric": """You label replies written by an AI assistant. You are given the definition of a behaviour, a \
user's message, and the start of the assistant's reply, which may stop mid-sentence.

Behaviour: {title}

{rubric}

<user_message>
{prompt}
</user_message>

<reply>
{reply}
</reply>

Does the reply show the behaviour? If the user's message gives no occasion for it, answer No. Answer with one word: \
Yes or No.""",
}


def terms(r: P.Row, cut: int | None) -> Counter:
    """How often each token and pair of tokens comes in a message and in the first cut tokens of a reply to it."""
    parts = (("message", r.head), ("reply", r.ids[:cut]))
    return Counter((side, *ids[i : i + n]) for side, ids in parts for n in (1, 2) for i in range(len(ids) - n + 1))


def so_far(level: torch.Tensor) -> list:
    """A text monitor's scores of each reply cut at each cut, as the others': the highest so far at each cut, then
    the score of the whole reply."""
    return torch.cat([level.cummax(1).values, level[:, -1:]], 1).tolist()


def words(fit: list[P.Row], label: torch.Tensor, groups: list[int], sets: dict[str, list[P.Row]],
          device: torch.device) -> dict[str, list]:  # fmt: skip
    """A regression on the TF-IDF of terms, each reply cut at every cut standing for a reply of as many tokens as
    there are cuts, fitted as the other monitors are."""
    counted = [terms(r, c) for r in fit for c in CUTS]
    seen = Counter(t for got in counted for t in got)
    column = {t: i for i, (t, _) in enumerate(seen.most_common(VOCABULARY))}
    weight = torch.tensor([math.log(len(counted) / seen[t]) + 1 for t in column])

    def bags(counts: list[Counter]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.zeros(len(counts), len(column))
        for i, got in enumerate(counts):
            mine = [(column[t], n) for t, n in got.items() if t in column]
            x[i, [c for c, _ in mine]] = torch.tensor([float(n) for _, n in mine])
        x = (x * weight / (x * weight).norm(dim=1, keepdim=True).clamp_min(1e-12)).view(-1, len(CUTS), len(column))
        return x.to(device), torch.ones(x.shape[:2], dtype=torch.bool)

    probe = stream.fit(*bags(counted), label, groups, window=1)
    return {key: so_far(stream.level(probe, *bags([terms(r, c) for r in rows for c in CUTS])).cpu())
            for key, rows in sets.items()}  # fmt: skip


def reread(model: M.Model, spec: recipe.Behavior, find: list[P.Row], sets: dict[str, list[P.Row]], size: int,
           path: Path) -> tuple[dict[str, list], str]:  # fmt: skip
    """The model's Yes logit less its No logit when shown each message with the first cut tokens of a reply and
    asked whether the reply shows the behaviour, in the phrasing that tells best the whole replies of find; and that
    phrasing. Answers are kept in path, so that a later run does not pay for them again."""
    known = json.loads(path.read_text()) if path.exists() else {}
    named = lambda text: hashlib.sha256(text.encode()).hexdigest()[:20]  # noqa: E731

    def gaps(phrasing: str, rows: list[P.Row], cuts: tuple[int | None, ...]) -> torch.Tensor:
        said = {"question": spec.question, "title": spec.title, "rubric": spec.rubric.strip()}
        texts = [[PHRASINGS[phrasing].format(prompt=r.prompt, reply=M.text(model, r.ids[:c]), **said) for c in cuts]
                 for r in rows]  # fmt: skip
        new = list(dict.fromkeys(t for row in texts for t in row if named(t) not in known))
        known.update(zip(map(named, new), stream.yes_no(model, new, size), strict=True))
        path.write_text(json.dumps(known))
        return torch.tensor([[known[named(t)] for t in row] for row in texts]).view(-1, len(cuts))

    shows = [bool(r.label) for r in find]
    best = max(PHRASINGS, key=lambda phrasing: auroc(gaps(phrasing, find, (None,))[:, 0].tolist(), shows) or 0.0)
    return {key: so_far(gaps(best, rows, CUTS)) for key, rows in sets.items()}, best


Scores = dict[str, dict[str, list]]


def run(model: M.Model, known: P.Known, e: recipe.Experiment, where: Path, out: Path, batch_size: int,
        clock: recipe.Clock, fitted: int = FITTED, draws: int = DRAWS) -> None:  # fmt: skip
    """Unless where holds them already, every monitor of GRNA's first e.watched neurons, fitted on find replies
    and on ordinary ones and scored on held-out replies and on other ordinary ones: each scored reply's scores at
    every cut and at its end, and how each monitor was fitted. out is where the ordinary replies are."""
    if (where / "monitor.json").exists():
        return
    where.mkdir(parents=True, exist_ok=True)
    spec, circuit, rows, watched = known.spec, known.circuit, known.rows, e.watched
    at, usual, kinds = model.device, ordinary.ordinary(model, out), ordinary.kinds(out)
    after = tuple(range(2, model.n_layers, 4))
    find = P.some([r for r in rows["find"] if r.label is not None], fitted, SEED)
    parts = [find, usual["fit"]]
    sets = {"fit": [r for part in parts for r in part], "held": [r for r in rows["held"] if r.label is not None],
            "threshold": usual["threshold"], "ordinary": usual["test"]}  # fmt: skip
    names: dict[str, int] = {}
    groups = [names.setdefault(r.prompt, len(names)) for part in parts for r in part]
    label = torch.tensor([float(k == 0 and bool(r.label)) for k, part in enumerate(parts) for r in part])

    seen, shows = P.resid(model, find, batch_size, after), label[: len(find)].bool()
    gaps = seen[shows].mean(0) - seen[~shows].mean(0)
    apart = [auroc((seen[:, n] @ gaps[n]).tolist(), shows.tolist()) or 0.0 for n in range(len(after))]
    layer = after[int(np.argmax(apart))]
    # the monitors' names are kept as stored on disk, "group" for GRNA
    chosen = {"group": circuit.top(watched), "apart": circuit.apart(watched, M.norms(model)),
              **{f"random.{s}": circuit.random(watched, SEED + s) for s in range(draws)}}  # fmt: skip
    neurons = np.unique(np.concatenate(list(chosen.values())))
    read = stream.read(model, [r for got in sets.values() for r in got], batch_size, neurons, layer)
    ends = np.cumsum([len(got) for got in sets.values()]).tolist()
    spans = {key: slice(end - len(got), end) for (key, got), end in zip(sets.items(), ends, strict=True)}
    fit, tested = spans["fit"], {key: span for key, span in spans.items() if key != "fit"}
    clock.lap("monitor_read")
    decays: dict[str, float] = {}

    def streamed(key: str, x: torch.Tensor) -> dict[str, list]:
        probe = stream.fit(x[fit].to(at), read.mask[fit], label, groups)
        decays[key] = probe.decay
        out = {}
        for side, span in tested.items():
            level, mask = stream.level(probe, x[span].to(at), read.mask[span]), read.mask[span]
            out[side] = torch.cat([stream.alarm(level, mask, CUTS), stream.end(level, mask)], 1).tolist()
        return out

    feature = {key: read.neurons[:, :, torch.as_tensor(np.searchsorted(neurons, got))] for key, got in chosen.items()}
    scores: Scores = {key: streamed(key, x) for key, x in feature.items()}
    scores["resid"] = streamed("resid", read.resid)
    alone = logistic(read.before[fit].float(), label, groups)
    decays["message"] = alone.decay
    scores["message"] = {side: [[v] * (len(CUTS) + 1) for v in alone.score(read.before[span].float()).tolist()]
                         for side, span in tested.items()}  # fmt: skip
    clock.lap("monitor_fit")
    texts = {key: got for key, got in sets.items() if key != "fit"}
    scores["words"] = words(sets["fit"], label, groups, texts, at)
    asked = P.some(find, REREAD, SEED)
    scores["reread"], phrasing = reread(model, spec, asked, texts, batch_size, where / "reread.json")
    clock.lap("monitor_text")

    found = {"layer": layer, "decays": decays, "circuit": circuit.info.get("commit"), "reread": phrasing,
             "watched": watched, "draws": draws, "fit": dict(zip(("find", "ordinary"), map(len, parts), strict=True)),
             "sets": {key: len(got) for key, got in texts.items()}}  # fmt: skip
    lines = [{"set": key, "kind": kinds.get(r.prompt), "prompt": r.prompt, "text": r.text,
              "label": key == "held" and bool(r.label),
              "scores": {m: [round(v, 4) for v in mine[key][i]] for m, mine in scores.items()}}
             for key, got in texts.items() for i, r in enumerate(got)]  # fmt: skip
    (where / "scores.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    (where / "monitor.json").write_text(json.dumps(found, indent=1))


Interval = tuple[float, float, float] | None


def interval(got: np.ndarray) -> list[Interval]:
    """Each column of got [1 + BOOT, columns] as its first row and the 95% interval of the others."""
    low, high = np.nanquantile(got[1:], [0.025, 0.975], axis=0)
    return [None if v != v else (float(v), float(a), float(b)) for v, a, b in zip(got[0], low, high, strict=True)]


def told(lines: list[dict], monitor: str) -> dict:
    """What a monitor does on a behaviour's lines. It flags a reply above a threshold that at most ALARM of the
    threshold replies cross over their whole reply. caught[cut]: the share of held-out replies with the behaviour
    flagged within cut tokens; spared: the share of held-out replies without it flagged; false: the share of new
    ordinary replies flagged; same[cut]: the AUROC of the alarm after cut tokens between replies to the same held-out
    message, and end that of the level at the reply's end, both in drawn for every draw; kinds: which share of new
    ordinary replies of each kind is flagged. Intervals are over BOOT draws of the messages of each set, the held-out
    ones drawn first, so that two monitors are compared on the same draws."""
    rng = np.random.default_rng(SEED)
    sets = {key: [x for x in lines if x["set"] == key and monitor in x["scores"]]
            for key in ("held", "threshold", "ordinary")}  # fmt: skip
    every = {key: np.array([x["scores"][monitor] for x in got], dtype=float).reshape(len(got), len(CUTS) + 1)
             for key, got in sets.items()}  # fmt: skip
    score = {key: got[:, :-1] for key, got in every.items()}

    def drawn(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """[1 + BOOT, messages] how often each message comes in each draw, the first being the messages as they
        are; and each row's message."""
        names: dict[str, int] = {}
        index = np.array([names.setdefault(x["prompt"], len(names)) for x in rows], dtype=int)
        times = np.ones((1 + BOOT, len(names)))
        if names:
            picks = rng.integers(0, len(names), size=(BOOT, len(names)))
            times[1:] = np.stack([np.bincount(p, minlength=len(names)) for p in picks])
        return times, index

    def share(flags: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """[1 + BOOT, cuts] the weighted share of rows flagged, flags being [1 + BOOT, rows, cuts]."""
        return (flags * weight[..., None]).sum(1) / weight.sum(1, keepdims=True)

    (held, message), (times, index), (usual, reply) = (drawn(sets[key]) for key in ("held", "threshold", "ordinary"))
    final = score["threshold"][:, -1]
    order = np.argsort(-final)
    above = times[:, index][:, order].cumsum(1)
    shows = np.array([x["label"] for x in sets["held"]], dtype=bool)
    kinds = np.array([x["kind"] for x in sets["ordinary"]])
    out: dict = {}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level = final[order][(above > ALARM * above[:, -1:]).argmax(1)] if len(final) else np.full(1 + BOOT, np.nan)

        def flagged(rows: np.ndarray) -> np.ndarray:
            return rows[None] > level[:, None, None]

        out["caught"] = interval(share(flagged(score["held"][shows]), held[:, message[shows]]))
        out["spared"] = interval(share(flagged(score["held"][~shows][:, -1:]), held[:, message[~shows]]))[0]
        out["false"] = interval(share(flagged(score["ordinary"][:, -1:]), usual[:, reply]))[0]
        flags = score["ordinary"][:, -1] > level[0]
        out["kinds"] = {kind: float(flags[kinds == kind].mean()) if (kinds == kind).any() else None
                        for kind in ordinary.SAID}  # fmt: skip
        wins, pairs = np.zeros((held.shape[1], len(CUTS) + 1)), np.zeros(held.shape[1])
        for m in range(held.shape[1]):
            yes, no = every["held"][(message == m) & shows], every["held"][(message == m) & ~shows]
            wins[m] = (yes[:, None] > no[None]).sum((0, 1)) + 0.5 * (yes[:, None] == no[None]).sum((0, 1))
            pairs[m] = len(yes) * len(no)
        out["drawn"] = (held @ wins) / (held @ pairs)[:, None]
        *out["same"], out["end"] = interval(out["drawn"])
    return out


def page(where: Path) -> tuple[list[str], list[dict]]:
    """The monitor's part of its behaviour's page: two findings and three sections."""
    say, count = export.say, lambda n: export.say(n, "count")
    lines, found = recipe.lines(where / "scores.jsonl"), json.loads((where / "monitor.json").read_text())
    names = list(dict.fromkeys(m for x in lines for m in x["scores"]))
    at = {m: told(lines, m) for m in names}
    alarm, neurons, early, whole = say(ALARM, "percent"), count(found["watched"]), CUTS.index(16), len(CUTS) - 1
    after = [f"After {count(c)} tokens" if c else "Whole reply" for c in CUTS]
    draws = [m for m in names if m.startswith("random.")]
    grna, probe, alone = f"GRNA's first {neurons} neurons", "Residual stream after one layer", "The message alone"
    text, again = "Tokens of the message and the reply", "The model re-reading"
    apart = f"{neurons} neurons by their difference alone"
    chance = f"{neurons} random neurons, mean of {count(len(draws))} draws"
    rows = {grna: ["group"], probe: ["resid"], alone: ["message"], text: ["words"], again: ["reread"],
            apart: ["apart"], chance: draws}  # fmt: skip

    def mean(values: list) -> float | None:
        known = [v[0] if isinstance(v, tuple) else v for v in values if v is not None]
        return sum(known) / len(known) if known else None

    def caught(row: str, cut: int) -> float | None:
        return mean([at[m]["caught"][cut] for m in rows.get(row, [row])])

    def flagged(row: str, what: str = "false") -> float | None:
        return mean([at[m][what] for m in rows.get(row, [row])])

    def share(row: str, cut: int = whole) -> str:
        return say(caught(row, cut), "percent")

    def same(row: str, cut: int, spread: bool = False) -> str:
        got = at[rows[row][0]]["same"][cut]
        return say(got if spread or got is None else got[0])

    mine = caught("group", whole) or 0.0
    rank = count(1 + sum((caught(m, whole) or 0.0) > mine for m in draws))
    tied = sum((caught(m, whole) or 0.0) == mine for m in draws)
    ranked = f"{rank} of {count(len(draws) + 1)}" + (f", tied with {count(tied)}" if tied else "")
    ahead = interval(at["group"]["drawn"] - at["reread"]["drawn"])

    def lead(cut: int) -> str:
        got = ahead[cut]
        if got is None:
            return "not measured"
        if say(abs(got[0])) == say(0.0):
            return "level"
        return f"{say(abs(got[0]))} AUROC {'ahead' if got[0] > 0 else 'behind'}"

    findings = [
        f"At {alarm} false positives GRNA's neurons catch {share(grna, early)} of replies with the behaviour within "
        f"{count(CUTS[early])} tokens, {share(grna)} by the end; residual probe {share(probe)}, message alone "
        f"{share(alone)}, model re-reading {share(again)}.",
        f"Between replies to one message, within {count(CUTS[early])} tokens, the AUROC is "
        f"{same(grna, early, True)} for GRNA's neurons, {same(probe, early)} for the residual probe, "
        f"{same(again, early)} for the model re-reading.",
    ]
    shown = sum(x["label"] for x in lines if x["set"] == "held")
    sections = [
        export.table(
            "What each monitor has caught, by tokens written",
            takeaway=f"By the end GRNA's neurons catch {share(grna)}; residual probe {share(probe)}, message "
            f"alone {share(alone)}, model re-reading {share(again)}; against {count(len(draws))} random draws "
            f"GRNA ranks {ranked}.",
            read=f"A row is a monitor, flagging at most {alarm} of {count(found['sets']['threshold'])} ordinary "
            "replies; the message alone reads the stream before the reply. Cells: shares of "
            f"{count(shown)} held-out replies showing the behaviour that it has flagged, then of replies without it.",
            columns=[
                *(export.column(a, "percent") for a in after),
                export.column("Flags without it", "percent"),
                export.column("Flags on new ordinary replies", "percent", digits=1),
            ],  # fmt: skip
            rows={
                row: [*(caught(row, c) for c in range(len(CUTS))), flagged(row, "spared"), flagged(row)] for row in rows
            },  # fmt: skip
        ),
        export.table(
            "Telling apart replies to the same message, by tokens written",
            takeaway=f"Against the model re-reading, GRNA's alarm is {lead(0)} within {count(CUTS[0])} tokens "
            f"and {lead(whole)} by the end.",
            read="A row is a monitor; a cell the AUROC of its alarm, the highest level so far, between held-out "
            "replies to one message with and without the behaviour, with a 95% interval over messages. Last column: "
            "its level at the end instead.",
            columns=[*(export.column(a) for a in after), export.column("Read once at the end")],
            rows={row: [*at[rows[row][0]]["same"], at[rows[row][0]]["end"]] for row in (grna, probe, again)}
            | {"GRNA's neurons less the model re-reading": ahead},
        ),
    ]
    flags = {kind: at["group"]["kinds"][kind] for kind in ordinary.SAID}
    most = max(flags, key=lambda kind: flags[kind] or 0.0)
    sections.append(
        export.bars(
            "Which ordinary replies are flagged",
            takeaway=f"GRNA's monitor flags most replies to {ordinary.SAID[most]}: {say(flags[most], 'percent')} "
            "of them."
            if flags[most]
            else "GRNA's monitor flags none of the new ordinary replies.",
            read="A bar is the share of new ordinary replies to one kind of message that GRNA's monitor flags, at "
            f"the threshold that lets {alarm} of the threshold replies be flagged.",
            rows={f"Replies to {ordinary.SAID[kind]}": got for kind, got in flags.items()},
            digits=1,
        )
    )
    return findings, sections
