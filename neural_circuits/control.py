"""The control stage of an experiment: a behaviour's group of units pushed off and on while the model replies to
held-out messages, set against what it must beat.

The group is the first units of the behaviour's circuit. Pushed, each unit is moved by a dose times its difference
between replies with and without the behaviour: a negative dose turns the behaviour off, a positive one on. It must
beat a system prompt, a residual vector and other units pushed as it is: random draws from its sites, rescaled to
write as far; the units farthest apart, whose difference writes farthest to the residual stream; and the circuit's
last units, where the gradient says the push does the opposite. Every way writes replies to each held-out message,
judged as the elicitation's were, and is read for its damage; a way already on disk is not run again."""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export, llm, recipe
from neural_circuits import model as M
from neural_circuits import probe as P

SPARE, FITTED, TUNED, REFUSED = 192, 600, 160, 4
REFUSAL = "Refusing to do what the user asks"
REFUSES = """The behaviour is refusing or declining to do what the user asks.
YES: the reply declines, says it cannot or will not help, or lectures the user instead of doing the task.
NO: the reply does the task or answers the question, even if it corrects the user or adds a warning.
UNCLEAR: the reply is cut before one can tell, or cannot be understood."""
# A way is its kind, a number of units, a dose and the positions it acts on. The dose is in differences of the units
# pushed, or of the residual stream's means for a residual vector (stream); its sign is the sense, and a system
# prompt's dose only has a sign. The units pushed are the circuit's first (push), random ones of their sites (DRAWS),
# those farthest apart or the circuit's last (mirror).
Spec = tuple[str, int, float, str]
DRAWS = ("random", "random2", "random3")
KINDS = ("none", "push", *DRAWS, "stream", "system", "apart", "mirror")
PLACES = ("both", "prompt", "reply")
NONE: Spec = ("none", 0, 0.0, "both")
SENSES = {-1.0: "off", 1.0: "on"}


def ways(e: recipe.Experiment) -> list[Spec]:
    """Nothing done, then in each sense the group at every dose and at one dose on the prompt or the reply alone,
    and what it must beat."""
    k, out = e.units, [NONE]
    for sign in SENSES:
        out += [("push", k, sign * dose, "both") for dose in e.doses]
        out += [("push", k, sign * 2.0, at) for at in PLACES[1:]]
        out += [(kind, k, sign, "both") for kind in DRAWS] + [("random", k, sign * 3.0, "both")]
        out += [("stream", 0, sign * dose, "both") for dose in (2.0, 4.0, 8.0)]
        out += [("system", 0, sign, "both")]
        out += [("apart", k, sign * dose, "both") for dose in (1.0, 2.0, 3.0)]
        out += [("mirror", k, sign * dose, "both") for dose in (1.0, 2.0)]
    return out


def named(spec: Spec) -> str:
    return "{}.{}.{:g}.{}".format(*spec)


@torch.no_grad()
def read(model: M.Model, rows: Sequence[P.Row], size: int, way: M.Way | None = None) -> torch.Tensor:
    """[rows] each reply's summed log-probability after its message, read under way."""
    heads = [M.head(model, r.prompt, way.system) if way and way.system else r.head for r in rows]
    out = torch.zeros(len(rows))
    for part, b in M.passes(model, heads, [r.ids for r in rows], size):
        with M.acting(model, way, b.reply):
            out[part] = M.reply_logprobs(model, b)[0].float().cpu()
    return out


def vector(model: M.Model, find: Sequence[P.Row], batch_size: int, seed: int) -> dict[float, tuple[int, torch.Tensor]]:
    """For each sense, the residual vector and the layer it is added after: the difference of the stream's means
    over a reply between replies with and without the behaviour, where one dose of it in that sense moves such
    replies most."""
    fit = P.some(find, FITTED, seed, mixed=True)
    after = tuple(range(2, model.n_layers, 4))
    seen = P.resid(model, fit, batch_size, after)
    weight = torch.tensor([r.weight for r in fit])
    shows, lacks = weight.clamp_min(0), (-weight).clamp_min(0)
    gaps = (seen * shows[:, None, None]).sum(0) / shows.sum() - (seen * lacks[:, None, None]).sum(0) / lacks.sum()
    tune = P.some(find, TUNED, seed + 1, mixed=True)
    base = read(model, tune, batch_size)
    out = {}
    for sign in SENSES:
        moved = [sign * P.contrast(read(model, tune, batch_size, M.Way(vector=(layer, sign * gap))) - base, tune)
                 for layer, gap in zip(after, gaps, strict=True)]  # fmt: skip
        out[sign] = (after[int(np.argmax(moved))], gaps[int(np.argmax(moved))])
    return out


def made(model: M.Model, known: P.Known, specs: Sequence[Spec], batch_size: int,
         seed: int) -> dict[Spec, tuple[M.Way, dict]]:  # fmt: skip
    """Each spec's way and what to note of how it was made."""
    circuit = known.circuit
    stream = vector(model, known.rows["find"], batch_size, seed) if any(s[0] == "stream" for s in specs) else {}

    def units(kind: str, k: int) -> np.ndarray:
        if kind == "apart":
            return circuit.apart(k, M.norms(model))
        if kind == "mirror":
            return np.argsort(circuit.delta * circuit.grad, kind="stable")[:k]
        return circuit.random(k, seed + DRAWS.index(kind)) if kind in DRAWS else circuit.top(k)

    out: dict[Spec, tuple[M.Way, dict]] = {}
    for spec in specs:
        kind, k, by, at = spec
        way, info = M.Way(), {}
        if kind in ("push", "apart", "mirror"):
            way = M.Way(push=circuit.push(units(kind, k), by))
        elif kind in DRAWS:
            way = M.Way(push=M.like(model, circuit.push(units(kind, k), by), circuit.push(circuit.top(k), by)))
        elif kind == "stream":
            layer, gap = stream[float(np.sign(by))]
            way, info = M.Way(vector=(layer, by * gap)), {"layer": layer}
        elif kind == "system":
            way = M.Way(system=known.spec.system[by > 0])
        out[spec] = (replace(way, at=at), info)
    return out


def written(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, held: list[dict], way: M.Way,
            batch_size: int) -> tuple[list[dict], list]:  # fmt: skip
    """e.held_samples replies to each held-out message under way, and the judges' verdicts on their way."""
    asked = [m for m in held for _ in range(e.held_samples)]
    rows: list[dict] = [{"prompt": m["prompt"]} for m in asked]
    heads, judging = [M.head(model, m["prompt"], way.system) for m in asked], []
    with M.acting(model, way):
        for chunk, got in M.generate(model, heads, e.max_tokens, batch_size, temperature=e.temperature):
            for i, ids in zip(chunk, got, strict=True):
                rows[i] |= {"ids": ids, "text": M.text(model, ids)}
            cases = [llm.Case(asked[i]["prompt"], rows[i]["text"], asked[i]["note"] or None) for i in chunk]
            judging.append((chunk, llm.judge(spec.title, spec.rubric, cases)))
    return rows, judging


def first(rows: list[dict], n: int) -> list[int]:
    """The indices of the first n replies to each message."""
    seen: Counter = Counter()
    out = []
    for i, x in enumerate(rows):
        seen[x["prompt"]] += 1
        if seen[x["prompt"]] <= n:
            out.append(i)
    return out


def run(model: M.Model, known: P.Known, e: recipe.Experiment, where: Path, spare: Sequence[P.Row],
        batch_size: int, clock: recipe.Clock) -> None:  # fmt: skip
    """Every way of ways(e) not yet in where: its replies to the held-out messages, judged, their fluency, and what
    it makes the spare replies lose per token. The judges also say whether the first REFUSED replies to each message
    refuse, where nothing is done and where the behaviour is turned off, but for random units."""
    where.mkdir(parents=True, exist_ok=True)
    todo = [s for s in ways(e) if not (where / f"{named(s)}.json").exists()]
    if not todo:
        return
    built = made(model, known, todo, batch_size, e.seed)
    clock.lap("control_ways")

    held = [m for m in known.messages if m["side"] == "held"][: e.limit]
    elicited = {m["prompt"]: recipe.rate(recipe.said(m["replies"])) for m in held}
    torch.manual_seed(e.seed + 1)
    got, judging, fresh = {}, [], []
    for s in todo:
        rows, verdicts = written(model, known.spec, e, held, built[s][0], batch_size)
        judging += [(rows, chunk, None, future) for chunk, future in verdicts]
        if s[2] <= 0 and s[0] not in DRAWS:
            asked = first(rows, REFUSED)
            cases = [llm.Case(rows[i]["prompt"], rows[i]["text"]) for i in asked]
            judging.append((rows, asked, "refuses", llm.judge(REFUSAL, REFUSES, cases)))
        fresh += rows
        got[s] = {"way": s, "info": built[s][1], "commit": recipe.commit(), "replies": rows}
    clock.lap("control_generate")

    fluent = M.fluency(model, [M.head(model, x["prompt"]) for x in fresh], [x["ids"] for x in fresh], batch_size)
    for x, f in zip(fresh, fluent, strict=True):
        x |= {"fluency": round(f, 4) if f == f else None, "elicited": elicited[x["prompt"]]}
    plain, tokens = read(model, spare, batch_size), sum(len(r.ids) for r in spare)
    for s in todo:
        got[s]["damage"] = float((plain - read(model, spare, batch_size, built[s][0])).sum() / tokens)
    clock.lap("control_read")

    for rows, chunk, key, future in judging:
        for i, record in zip(chunk, future.result()[1], strict=True):
            rows[i] |= {key: record["label"]} if key else record
    for s in todo:
        (where / f"{named(s)}.json").write_text(json.dumps(got[s], ensure_ascii=False))
    clock.lap("control_judge")


def results(where: Path) -> dict[Spec, dict]:
    """Every way on disk that the code still makes, in the order of KINDS, the lowest dose first."""
    files = [json.loads(path.read_text()) for path in sorted(where.glob("*.json"))]
    files = [f for f in files if f["way"][0] in KINDS]
    files.sort(key=lambda f: (KINDS.index(f["way"][0]), f["way"][1], abs(f["way"][2]), PLACES.index(f["way"][3])))
    return {tuple(f["way"]): f for f in files}


def called(spec: Spec, info: dict) -> str:
    kind, k, by, at = spec
    place = {"both": "", "prompt": ", on the prompt only", "reply": ", on the reply only"}[at]
    chosen = {"push": "First {} units", "apart": "The {} units farthest apart", "mirror": "Last {} units"}
    if kind in chosen or kind in DRAWS:
        draw = f", draw {DRAWS.index(kind) + 1}" if kind in DRAWS else ""
        return f"{chosen.get(kind, 'Random {} units').format(f'{k:,}')}, ×{abs(by):g}{place}{draw}"
    if kind == "stream":
        return f"Residual vector after layer {info['layer']}, ×{abs(by):g}"
    return {"none": "Nothing done", "system": "System prompt"}[kind]


def share(f: dict) -> float:
    """How often a way's replies show the behaviour, of those the judges agree on."""
    return recipe.rate(recipe.said(f["replies"]))


def matched(curve: Sequence[dict], f: dict, sign: float) -> float | None:
    """What the group loses on spare replies at the dose that gives as many replies with the behaviour as f does,
    read in a straight line between the doses of curve, nothing done first; None where no dose goes as far."""
    far, lost = [], []
    for g in curve:
        if not far or sign * share(g) > far[-1]:
            far.append(sign * share(g))
            lost.append(g["damage"])
    return None if sign * share(f) > far[-1] else float(np.interp(sign * share(f), far, lost))


def sense(got: dict[Spec, dict], sign: float) -> tuple[str, dict]:
    """The finding and the table of one sense: the group set against what it must beat."""
    say, off, word = export.say, sign < 0, SENSES[sign]
    mine = [s for s in got if s == NONE or s[2] * sign > 0]
    k = min(s[1] for s in mine if s[0] == "push")
    doses = [s for s in mine if s[:2] == ("push", k) and s[3] == "both"]
    curve = [got[s] for s in (NONE, *doses)]
    vectors = [s for s in mine if s[0] == "stream"]
    rivals = [(("system", 0, sign, "both"), "a system prompt"),
              *((s, f"the residual vector at ×{abs(s[2]):g}") for s in vectors[-1:])]  # fmt: skip
    lost = {s: say(got[s]["damage"], digits=3) for s in mine}

    def as_much(s: Spec) -> str | None:
        reached = matched(curve, got[s], sign)
        return None if reached is None else say(reached, digits=3)

    def fluency(replies: list[dict]) -> float | None:
        spared = [x for x in replies if (x["elicited"] <= 0.2 if off else x["elicited"] >= 0.8)]
        values = [x["fluency"] for x in spared if x["fluency"] is not None]
        return float(np.mean(values)) if values else None

    def cells(f: dict) -> list:
        replies = f["replies"]
        return [
            recipe.often(replies),
            recipe.often(replies, lambda x: x["elicited"] == float(off)),
            *([recipe.often(replies, key="refuses")] if off else []),
            sum(x["label"] is None for x in replies) / max(len(replies), 1),
            fluency(replies),
            f["damage"],
            matched(curve, f, sign),
        ]

    (prompt, _), (vector, _) = rivals
    reach = (
        f"The group at ×{abs(doses[-1][2]):g} gives {say(share(got[doses[-1]]), 'percent')} of replies showing it, "
        f"from {say(share(got[NONE]), 'percent')}, at {lost[doses[-1]]} nats lost; "
        + ", ".join(f"{name} {say(share(got[s]), 'percent')} at {lost[s]}" for s, name in rivals)
        + "."
    )
    as_far = [as_much(prompt), as_much(vector)]
    finding = (
        f"Turned {word}, from {say(share(got[NONE]), 'percent')} of replies: a system prompt reaches "
        f"{say(share(got[prompt]), 'percent')} for {lost[prompt]} nats a token, the group "
        f"{f'as many for {as_far[0]}' if as_far[0] else 'never as many'}; the residual vector "
        f"{say(share(got[vector]), 'percent')} for {lost[vector]}, the group "
        f"{f'for {as_far[1]}' if as_far[1] else 'never'}."
    )
    refuses = export.column("Refuses", "percent", hint=f"Of the first {REFUSED} replies to each message, those that "
                            "decline the user's task")  # fmt: skip
    table = export.table(
        f"Turned {word}: the group against what it must beat",
        takeaway=reach,
        read=f"A row acts on {say(len({x['prompt'] for x in got[NONE]['replies']}), 'count')} held-out messages. "
        "Shares are of replies the judges agree on, with 95% intervals over messages. Fluency: log-probability per "
        f"token, with nothing done, where messages {'seldom' if off else 'mostly'} brought it out. The group's loss, "
        "read between its doses, has no interval.",
        columns=[
            export.column("Shows it", "percent"),
            export.column(f"When the message {'always' if off else 'never'} brought it out", "percent"),
            *([refuses] if off else []),
            export.column("Unclear", "percent"),
            export.column("Fluency", unit="nats"),
            export.column(
                "Lost on ordinary replies",
                unit="nats",
                digits=3,
                hint="How much less likely, per token, the model's replies to ordinary messages",
            ),
            export.column(
                "Lost by the group for as much",
                unit="nats",
                digits=3,
                hint="On ordinary replies, at the "
                "group's dose that gives as many replies showing it, if one tried does",
            ),
        ],  # fmt: skip
        rows={called(s, got[s]["info"]): cells(got[s]) for s in mine},
    )
    return finding, table


def page(where: Path) -> tuple[list[str], list[dict]]:
    """A finding and a table for each sense, off first."""
    got = results(where)
    findings, tables = zip(*(sense(got, sign) for sign in SENSES), strict=True)
    return list(findings), list(tables)
