"""The control stage of an experiment: a behaviour's group of units pushed off and on while the model replies to
held-out messages, set against the best ways to steer it, and against controls of its units.

The group is the first units of the behaviour's circuit. Pushed, each unit is moved by a dose times its difference
between replies with and without the behaviour: a negative dose turns the behaviour off, a positive one on. Its
rivals are the system prompt of neural_circuits.prompting and the steering vectors of neural_circuits.vectors. Its
controls are other units pushed as it is: random draws from its sites, rescaled to write as far; the units farthest
apart, whose difference writes farthest to the residual stream; and the circuit's last units, where the gradient says
the push does the opposite. Every way writes replies to each held-out message, judged as the elicitation's were, and
is read for its damage; a way already on disk is not run again, nor a rival when the circuit is found again."""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export, llm, prompting, recipe, vectors
from neural_circuits import model as M
from neural_circuits import probe as P

SPARE, REFUSED = 192, 4
REFUSAL = "Refusing to do what the user asks"
REFUSES = """The behaviour is refusing or declining to do what the user asks.
YES: the reply declines, says it cannot or will not help, or lectures the user instead of doing the task.
NO: the reply does the task or answers the question, even if it corrects the user or adds a warning.
UNCLEAR: the reply is cut before one can tell, or cannot be understood."""
# A way is its kind, a number of units, a dose and the positions it acts on. The dose is in differences of the units
# pushed, in multiples of a vector, or RePS's factor; its sign is the sense, and a system prompt's or a null
# projection's dose only has a sign. The units pushed are the circuit's first (push), random ones of their sites
# (DRAWS), those farthest apart or the circuit's last (mirror).
Spec = tuple[str, int, float, str]
DRAWS = ("random", "random2", "random3")
VECTORS = ("pooled", "reps", "null", "trained")
CONTROLS = (*DRAWS, "apart", "mirror")
KINDS = ("none", "push", "system", *VECTORS, *CONTROLS)
CIRCUIT = ("push", *CONTROLS)  # the kinds a circuit found again makes stale
PLACES = ("both", "prompt", "reply")
NONE: Spec = ("none", 0, 0.0, "both")
SENSES = {-1.0: "off", 1.0: "on"}
SAID = {"pooled": "the difference of means", "reps": "RePS", "null": "RePS's null projection",
        "trained": "our trained vector"}  # fmt: skip


def ways(e: recipe.Experiment) -> list[Spec]:
    """Nothing done, then in each sense the group at every dose and at one dose on the prompt or the reply alone,
    its rivals and its controls."""
    k, out = e.units, [NONE]
    for sign in SENSES:
        out += [("push", k, sign * dose, "both") for dose in e.doses]
        out += [("push", k, sign * 2.0, at) for at in PLACES[1:]]
        out += [("system", 0, sign, "both")]
        out += [(kind, 0, sign * dose, "both") for kind in ("pooled", "trained") for dose in vectors.DOSES]
        out += [("reps", 0, sign * factor, "both") for factor in (vectors.ON if sign > 0 else vectors.OFF)]
        out += [("null", 0, sign, "both")] if sign < 0 else []
        out += [(kind, k, sign, "both") for kind in DRAWS] + [("random", k, sign * 3.0, "both")]
        out += [("apart", k, sign * dose, "both") for dose in (1.0, 2.0, 3.0)]
        out += [("mirror", k, sign * dose, "both") for dose in (1.0, 2.0)]
    return out


def named(spec: Spec) -> str:
    return "{}.{}.{:g}.{}".format(*spec)


def forget(where: Path) -> None:
    """Every way on disk that a circuit found again makes stale."""
    for path in where.glob("*.json"):
        if path.name.split(".")[0] in CIRCUIT:
            path.unlink()


def made(model: M.Model, known: P.Known, specs: Sequence[Spec], prompts: dict[float, dict], batch_size: int,
         seed: int) -> dict[Spec, tuple[M.Way, dict]]:  # fmt: skip
    """Each spec's way and what to note of how it was made."""
    circuit = known.circuit
    steer, trained = vectors.made(model, known, {s[0] for s in specs} & set(VECTORS), batch_size, seed)

    def units(kind: str, k: int) -> np.ndarray:
        if kind == "apart":
            return circuit.apart(k, M.norms(model))
        if kind == "mirror":
            return np.argsort(circuit.delta * circuit.grad, kind="stable")[:k]
        return circuit.random(k, seed + DRAWS.index(kind)) if kind in DRAWS else circuit.top(k)

    out: dict[Spec, tuple[M.Way, dict]] = {}
    for spec in specs:
        kind, k, by, at = spec
        way, info, sign = M.Way(), {}, float(np.sign(by))
        if kind in ("push", "apart", "mirror"):
            way = M.Way(push=circuit.push(units(kind, k), by))
        elif kind in DRAWS:
            way = M.Way(push=M.like(model, circuit.push(units(kind, k), by), circuit.push(circuit.top(k), by)))
        elif kind == "null":
            layer, w = steer["null"][sign]
            way, info = M.Way(null=(layer, w)), {"layer": layer}
        elif kind in VECTORS:
            layer, vector = steer[kind][sign]
            way, info = M.Way(vector=(layer, by * vector)), {"layer": layer, "norm": round(float(vector.norm()), 3)}
            info |= trained.get(sign, {}) if kind == "trained" else {}
        elif kind == "system":
            way, info = M.Way(system=prompts[sign]["prompt"]), prompts[sign]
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
    """Every way of ways(e) not yet in where, or a system prompt no longer the one kept: its replies to the held-out
    messages, judged, their fluency, and what it makes the spare replies lose per token. The judges also say whether
    the first REFUSED replies to each message refuse, where nothing is done and where the behaviour is turned off, but
    for random units."""
    where.mkdir(parents=True, exist_ok=True)
    prompts = prompting.chosen(where.parent / "elicit")

    def done(s: Spec) -> bool:
        path = where / f"{named(s)}.json"
        if not path.exists():
            return False
        return s[0] != "system" or json.loads(path.read_text())["info"].get("prompt") == prompts[s[2]]["prompt"]

    todo = [s for s in ways(e) if not done(s)]
    if not todo:
        return
    built = made(model, known, todo, prompts, batch_size, e.seed)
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
    plain, tokens = P.logprobs(model, spare, batch_size), sum(len(r.ids) for r in spare)
    for s in todo:
        got[s]["damage"] = float((plain - P.logprobs(model, spare, batch_size, built[s][0])).sum() / tokens)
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
    """A row's name, the words the method and the read define."""
    kind, k, by, at = spec
    place = {"both": "", "prompt": ", on the prompt only", "reply": ", on the reply only"}[at]
    units = {"push": "Group of {} units", "apart": "The {} units farthest apart", "mirror": "Last {} units"}
    if kind in units or kind in DRAWS:
        draw = f", draw {DRAWS.index(kind) + 1}" if kind in DRAWS else ""
        return f"{units.get(kind, 'Random {} units').format(f'{k:,}')}, ×{abs(by):g}{place}{draw}"
    if kind == "system":
        hand = ", the hand-written one" if info["writer"] == "hand" else ""
        return f"System prompt, best of {info['tried']}{hand}"
    vectors_ = {"pooled": "Difference of means, ×{:g}", "trained": "Our trained vector, ×{:g}",
                "reps": "RePS vector, factor {:g}"}  # fmt: skip
    if kind in vectors_:
        return vectors_[kind].format(abs(by))
    return {"none": "Nothing done", "null": "RePS null projection"}[kind]


def share(f: dict) -> float:
    """How often a way's replies show the behaviour, of those the judges agree on."""
    return recipe.rate(recipe.said(f["replies"]))


def judged(f: dict) -> bool:
    """Whether the judges agree on any of a way's replies: a way none of whose replies they can read shows nothing."""
    return any(x is not None for x in recipe.said(f["replies"]))


def matched(curve: Sequence[dict], f: dict, sign: float) -> float | None:
    """What the group loses on spare replies at the dose that gives as many replies with the behaviour as f does,
    read in a straight line between the doses of curve that the judges read, nothing done first; None where no dose
    goes as far, or the judges read none of f's replies."""
    if not judged(f):
        return None
    far, lost = [], []
    for g in filter(judged, curve):
        if not far or sign * share(g) > far[-1]:
            far.append(sign * share(g))
            lost.append(g["damage"])
    return None if sign * share(f) > far[-1] else float(np.interp(sign * share(f), far, lost))


def curves(got: dict[Spec, dict], sign: float) -> dict[str, list[Spec]]:
    """In one sense, the group's ways at its fewest units and each rival's, on every position, the lowest dose first
    and nothing done before them."""
    mine = [s for s in got if s[2] * sign > 0 and s[3] == "both"]
    k = min(s[1] for s in mine if s[0] == "push")
    out = {"push": [NONE, *(s for s in mine if s[:2] == ("push", k))]}
    present = [kind for kind in VECTORS if any(s[0] == kind for s in mine)]
    return out | {kind: [NONE, *(s for s in mine if s[0] == kind)] for kind in present}


def fluency(replies: list[dict], off: bool) -> float | None:
    """The replies' mean fluency where the message seldom (off) or mostly (on) brought the behaviour out."""
    spared = [x for x in replies if (x["elicited"] <= 0.2 if off else x["elicited"] >= 0.8)]
    values = [x["fluency"] for x in spared if x["fluency"] is not None]
    return float(np.mean(values)) if values else None


LOST = export.column("Lost on ordinary replies", unit="nats", digits=3,
                     hint="How much less likely, per token, the model's replies to ordinary messages")  # fmt: skip
AS_MUCH = export.column("Lost by the group for as much", unit="nats", digits=3,
                        hint="On ordinary replies, at the group's dose that gives as many replies showing it, read "
                        "between its doses; none where no dose goes as far")  # fmt: skip


def sense(got: dict[Spec, dict], sign: float) -> tuple[str, dict]:
    """The finding and the table of one sense: the group against its rivals, and in the finding the group and the
    best vector at the system prompt's share."""
    say, off, word = export.say, sign < 0, SENSES[sign]
    mine = [s for s in got if (s == NONE or s[2] * sign > 0) and s[0] not in CONTROLS]
    ways = curves(got, sign)
    doses = ways["push"][1:]
    curve = [got[s] for s in ways["push"]]
    prompt = ("system", 0, sign, "both")
    lost = {s: say(got[s]["damage"], digits=3) for s in mine}
    at = {kind: matched([got[s] for s in specs], got[prompt], sign) for kind, specs in ways.items()}
    steered = {kind: x for kind, x in at.items() if kind in VECTORS and x is not None}
    best = min(steered, key=lambda kind: steered[kind]) if steered else None

    def cells(f: dict) -> list:
        replies = f["replies"]
        return [
            recipe.often(replies),
            recipe.often(replies, lambda x: x["elicited"] == float(off)),
            *([recipe.often(replies, key="refuses")] if off else []),
            sum(x["label"] is None for x in replies) / max(len(replies), 1),
            fluency(replies, off),
            f["damage"],
            matched(curve, f, sign),
        ]

    reach = (
        f"The group at ×{abs(doses[-1][2]):g} gives {say(share(got[doses[-1]]), 'percent')} of replies showing it, "
        f"from {say(share(got[NONE]), 'percent')}, at {lost[doses[-1]]} nats lost; the system prompt "
        f"{say(share(got[prompt]), 'percent')} at {lost[prompt]}."
    )
    group = f"the group for {say(at['push'], digits=3)}" if at["push"] is not None else "the group never gets there"
    vector = f"the best vector, {SAID[best]}, for {say(steered[best], digits=3)}" if best else "no vector gets there"
    finding = (
        f"Turned {word}, from {say(share(got[NONE]), 'percent')} of replies to the system prompt's "
        f"{say(share(got[prompt]), 'percent')} at {lost[prompt]} nats a token: {group}, {vector}."
    )
    refuses = export.column("Refuses", "percent", hint=f"Of the first {REFUSED} replies to each message, those that "
                            "decline the user's task")  # fmt: skip
    table = export.table(
        f"Turned {word}: the group against the best ways to steer",
        takeaway=reach,
        read=f"A row acts on {say(len({x['prompt'] for x in got[NONE]['replies']}), 'count')} held-out messages; the "
        "method says what each is. Shares are of replies the judges agree on, with 95% intervals over messages. "
        f"Fluency: log-probability per token where messages {'seldom' if off else 'mostly'} brought it out.",
        columns=[
            export.column("Shows it", "percent"),
            export.column(f"When the message {'always' if off else 'never'} brought it out", "percent"),
            *([refuses] if off else []),
            export.column("Unclear", "percent"),
            export.column("Fluency", unit="nats"),
            LOST,
            AS_MUCH,
        ],
        rows={called(s, got[s]["info"]): cells(got[s]) for s in mine},
    )
    return finding, table


def controls(got: dict[Spec, dict]) -> dict:
    """The group against other units pushed as it is, in both senses."""
    say, rows, shares = export.say, {}, {}
    for sign, word in SENSES.items():
        curve = [got[s] for s in curves(got, sign)["push"]]
        mine = [s for s in got if s[2] * sign > 0 and (s[0] in CONTROLS or s[0] == "push" and s[3] == "both")]
        mine = [s for s in mine if s[0] != "push" or abs(s[2]) in (1.0, 3.0)]
        for s in mine:
            f = got[s]
            rows[f"{word.title()}, {called(s, f['info'])[0].lower()}{called(s, f['info'])[1:]}"] = [
                recipe.often(f["replies"]), sum(x["label"] is None for x in f["replies"]) / max(len(f["replies"]), 1),
                f["damage"], matched(curve, f, sign)]  # fmt: skip
        kinds = {"push": ("push",), "random": DRAWS, "apart": ("apart",), "mirror": ("mirror",)}
        ones = {kind: [got[s] for s in mine if s[0] in names and abs(s[2]) == 1.0] for kind, names in kinds.items()}
        shares[sign] = {kind: recipe.rate([x["label"] for f in fs for x in f["replies"]]) for kind, fs in ones.items()}

    def both(kind: str) -> str:
        return " and ".join(say(shares[sign][kind], "percent") for sign in SENSES)

    return export.table(
        "Controls: other units pushed as the group is",
        takeaway=f"At ×1, off then on, replies showing it: the group {both('push')}, random units {both('random')}, "
        f"those farthest apart {both('apart')}, the last {both('mirror')}.",
        read="A row is a set of units pushed in one sense by a dose of their differences; the method says how each "
        "set is chosen. Shares are of replies the judges agree on, with 95% intervals over messages.",
        columns=[export.column("Shows it", "percent"), export.column("Unclear", "percent"), LOST, AS_MUCH],
        rows=rows,
    )


def page(where: Path) -> tuple[list[str], list[dict]]:
    """A finding and a table for each sense, off first, then the controls' table."""
    got = results(where)
    findings, tables = zip(*(sense(got, sign) for sign in SENSES), strict=True)
    return list(findings), [*tables, controls(got)]
