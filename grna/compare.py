"""Steering vectors set against each other at equal damage: which makes the behaviour rarest, or most frequent, for the
same loss on ordinary replies?

A vector acts in one sense, off or on, at a size. Its damage is what the model's ordinary replies lose per token under
it. A search sets its size on some ordinary replies so that the damage is each of DAMAGES; the damage reported is read
on others. Its gain is how much likelier the held-out replies that show the behaviour become than the others to the
same message, less so when turning off. A system prompt has no size: it is one point, a damage and a gain. This screen
writes no reply and asks no judge.

Then the few interventions an experiment names write replies to the held-out messages and the judges label them, and
say whether replies refuse where nothing is done or the behaviour is turned off."""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from grna import llm, ordinary, prompting, search, vectors
from grna import model as M
from grna import replies as R
from grna.results import column, say, table

DAMAGES = (0.01, 0.03, 0.1, 0.3)  # nats per token that ordinary replies lose
FITTED, SPARE = 96, 192  # the ordinary replies a size is set on, and those its damage is read on
# a search stops within TOLERANCE of the damage asked, after TRIES sizes, or at the largest size
TOLERANCE, TRIES, LARGEST, STEP = 0.1, 10, 256.0, 8.0
SENSES = {"off": -1.0, "on": 1.0}
VECTORS = {"mean": "Difference of means", "gradient.vector": "Gradient vector"}
CHOICES = {"system": "highest rate", "system.spared": "least damage"}  # the two system prompts kept in a sense
REFUSED = 4  # the replies to each message that the judges read for a refusal
REFUSAL = "Refusing to do what the user asks"
REFUSES = """The behaviour is refusing or declining to do what the user asks.
YES: the reply declines, says it cannot or will not help, or lectures the user instead of doing the task.
NO: the reply does the task or answers the question, even if it corrects the user or adds a warning.
UNCLEAR: the reply is cut before one can tell, or cannot be understood."""
Job = tuple[str, str, float | None]  # a direction, a sense and a damage, none for a point
Judging = list[tuple[list[dict], list[int], str | None, Future]]  # replies, those judged, the verdicts' key, verdicts


@dataclass(frozen=True)
class Direction:
    """make gives the intervention of a size; a point, which has none, is given 1. info says how it was made."""

    make: Callable[[float], M.Intervention]
    info: dict = field(default_factory=dict)
    point: bool = False


def named(job: Job) -> str:
    direction, sense, damage = job
    return f"{direction}.{sense}" + ("" if damage is None else f".{damage:g}")


def directed(sign: float, layer: int, vector: torch.Tensor) -> Direction:
    """A steering vector added after a layer, in the sense of sign."""
    return Direction(lambda by: M.Intervention(vector=(layer, by * sign * vector)), {"layers": [layer]})


def directions(found: Mapping[str, vectors.Placed],
               prompts: Mapping[float, Sequence[dict]]) -> dict[tuple[str, str], Direction]:  # fmt: skip
    """Both vectors, then every system prompt, by name and sense."""
    out = {}
    for sense, sign in SENSES.items():
        for name, kind in zip(VECTORS, ("pooled", "gradient"), strict=True):
            out[name, sense] = directed(sign, *found[kind][sign])
        for n, r in enumerate(prompts[sign]):
            info = {key: r[key] for key in ("prompt", "writer", "rate")}
            system = M.Intervention(system=r["prompt"])
            out[f"prompt.{n}", sense] = Direction(lambda _, system=system: system, info, True)
    return out


def searched(read: Callable[[float], float], target: float, tried: dict[float, float]) -> float | None:
    """The size at which read, the damage of a size, is target, within TOLERANCE; else the nearest of TRIES more; None
    where the largest size damages less. tried holds every size read so far, and the new ones once read. Damage grows
    about as the square of the size, which places the next size to try past those tried; between two tried, a line in
    logarithms does."""
    low = lambda size: float(np.log(max(tried[size], target / STEP**2)))  # noqa: E731  damage may be 0, or below
    for _ in range(TRIES):
        near = min(tried, key=lambda size: abs(tried[size] - target)) if tried else None
        if near is not None and abs(tried[near] - target) <= TOLERANCE * target:
            return near
        above = min((size for size in tried if tried[size] >= target), default=None)
        below = max((size for size in tried if above is None or size < above), default=None)
        if above is None and below is None:
            size = 1.0
        elif above is None:
            assert below is not None
            if below >= LARGEST:
                return None
            size = min(LARGEST, below * float(np.sqrt(np.exp(np.log(target) - low(below)))))
        elif below is None:
            size = above * max(1 / STEP, float(np.sqrt(target / tried[above])))
        else:
            share = (np.log(target) - low(below)) / (np.log(tried[above]) - low(below))
            size = float(below * (above / below) ** np.clip(share, 0.1, 0.9))
        tried[size] = read(size)
    return min(tried, key=lambda size: abs(tried[size] - target))


def gained(moved: Sequence[float] | np.ndarray, weight: Sequence[float] | np.ndarray) -> search.Rated:
    """A gain from what each message's replies add to it and their positive weight, with a 95% interval drawing the
    messages with replacement."""
    up, by = np.asarray(moved, dtype=float), np.asarray(weight, dtype=float)
    picks = np.random.default_rng(0).integers(0, len(up), size=(2000, len(up)))
    low, high = np.quantile(up[picks].sum(1) / by[picks].sum(1), [0.025, 0.975])
    return float(up.sum() / by.sum()), float(low), float(high)


@dataclass
class Replies:
    """The replies a screen reads, by what they are for: ordinary ones to set a size on (fit) and to read its damage on
    (spare), and the held-out ones its gain is read on; and their log-probabilities with nothing done, kept in path."""

    model: M.Model
    rows: dict[str, list[R.Row]]
    batch_size: int
    path: Path

    def __post_init__(self) -> None:
        if not self.path.exists():
            every = [r for rows in self.rows.values() for r in rows]
            self.path.write_text(json.dumps(R.logprobs(self.model, every, self.batch_size).tolist()))
        kept = torch.tensor(json.loads(self.path.read_text()), dtype=torch.float64)
        self.plain = dict(zip(self.rows, kept.split([len(rows) for rows in self.rows.values()]), strict=True))

    def lost(self, intervention: M.Intervention, sides: Sequence[str]) -> dict[str, torch.Tensor]:
        """What each reply of the sides named loses under intervention, all read together."""
        every = [r for side in sides for r in self.rows[side]]
        read = R.logprobs(self.model, every, self.batch_size, intervention).double()
        parts = read.split([len(self.rows[side]) for side in sides])
        return {side: self.plain[side] - part for side, part in zip(sides, parts, strict=True)}

    def damage(self, side: str, lost: torch.Tensor) -> float:
        return float(lost.sum() / sum(len(r.ids) for r in self.rows[side]))

    def gain(self, sign: float, lost: torch.Tensor) -> dict:
        """The gain in a sense: what each message adds and its positive weight, then their total and its interval."""
        place = {group: n for n, group in enumerate(dict.fromkeys(r.group for r in self.rows["held"]))}
        moved, weight = np.zeros(len(place)), np.zeros(len(place))
        for r, x in zip(self.rows["held"], lost.tolist(), strict=True):
            moved[place[r.group]] -= sign * r.weight * x
            weight[place[r.group]] += max(r.weight, 0.0)
        return {"gain": gained(moved, weight), "moved": moved.tolist(), "weight": weight.tolist()}


def spared(model: M.Model, spec: search.Behavior, e: search.Experiment, held: Sequence[R.Row],
           out: Path) -> dict[str, list[R.Row]]:  # fmt: skip
    """The replies that a screen reads, as Replies names them, held being the held-out ones of the search."""
    usual = ordinary.ordinary(model, out, spec.words)
    return {"fit": R.some(usual["fit"], min(FITTED, len(usual["fit"]) // 2), e.seed),
            "spare": R.some(usual["test"], SPARE, e.seed),
            "held": R.some(held, len(held), e.seed, mixed=True)}  # fmt: skip


def screen(replies: Replies, ways: Mapping[tuple[str, str], Direction], damages: Sequence[float], where: Path) -> None:
    """Every direction at every damage and every point, a line each in screen.jsonl as it is read: size is what the
    search found, None where the largest one damages less, set its damage on the replies it was set on, damage its
    damage on the others. Every size tried is in tried.jsonl, and nothing on disk is read again."""
    done = {(x["direction"], x["sense"], x["asked"]) for x in search.lines(where / "screen.jsonl")}
    tried: dict[tuple[str, str], dict[float, float]] = {}
    for x in search.lines(where / "tried.jsonl"):
        tried.setdefault((x["direction"], x["sense"]), {})[x["size"]] = x["damage"]

    def write(name: str, line: dict) -> None:
        with (where / name).open("a") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    for (name, sense), way in ways.items():
        known, key = tried.setdefault((name, sense), {}), {"direction": name, "sense": sense}

        def read(size: float, way: Direction = way, key: dict = key) -> float:
            damage = replies.damage("fit", replies.lost(way.make(size), ("fit",))["fit"])
            damage = damage if np.isfinite(damage) else float("inf")  # a size that overflows is too large
            write("tried.jsonl", key | {"size": size, "damage": damage})
            return damage

        for asked in [None] if way.point else sorted(damages):
            if (name, sense, asked) in done:
                continue
            size = 1.0 if asked is None else searched(read, asked, known)
            line = key | {"asked": asked, "size": size, "info": way.info, "commit": search.commit()}
            if size is None:
                line["most"] = max(known.values())
            else:
                lost = replies.lost(way.make(size), ("spare", "held", *(["fit"] if way.point else [])))
                line["set"] = replies.damage("fit", lost["fit"]) if way.point else known[size]
                line |= {"damage": replies.damage("spare", lost["spare"])}
                line |= replies.gain(SENSES[sense], lost["held"])
            write("screen.jsonl", line)


def screened(where: Path) -> dict[Job, dict]:
    """The screen's lines, a gain as say writes it with its interval. A screen made at the tag grna-v1 also holds
    neurons and other vectors, which are left out."""
    return {(x["direction"], x["sense"], x["asked"]): x | ({"gain": tuple(x["gain"])} if "gain" in x else {})
            for x in search.lines(where / "screen.jsonl")
            if x["direction"] in VECTORS or "prompt" in x["info"]}  # fmt: skip


def kept(lines: Mapping[Job, dict], elicit: Path) -> dict[tuple[str, str], str]:
    """The point that each of CHOICES is in each sense, among the system prompts screened."""
    mine = {(SENSES[x["sense"]], x["info"]["prompt"]): x for x in lines.values() if "prompt" in x["info"]}
    lost = {key: x["set"] for key, x in mine.items()}
    chosen = {"system": prompting.chosen(elicit), "system.spared": prompting.spared(elicit, lost)}
    return {(choice, sense): mine[sign, chosen[choice][sign]["prompt"]]["direction"]
            for choice in CHOICES for sense, sign in SENSES.items()}  # fmt: skip


def written(model: M.Model, spec: search.Behavior, e: search.Experiment, held: list[dict], intervention: M.Intervention,
            batch_size: int) -> tuple[list[dict], list]:  # fmt: skip
    """e.held_samples replies to each held-out message under intervention, and the judges' verdicts as they come."""
    asked = [m for m in held for _ in range(e.held_samples)]
    rows: list[dict] = [{"prompt": m["prompt"]} for m in asked]
    heads, judging = [M.head(model, m["prompt"], intervention.system) for m in asked], []
    with M.intervene(model, intervention):
        for chunk, got in M.generate(model, heads, e.max_tokens, batch_size, temperature=e.temperature):
            for i, ids in zip(chunk, got, strict=True):
                rows[i] |= {"ids": ids, "text": M.text(model, ids)}
            cases = [llm.Case(asked[i]["prompt"], rows[i]["text"], asked[i]["note"] or None) for i in chunk]
            judging.append((chunk, search.judge(spec, cases)))
    return rows, judging


def answered(model: M.Model, spec: search.Behavior, e: search.Experiment, held: list[dict],
             intervention: M.Intervention, refusals: bool, batch_size: int) -> tuple[list[dict], Judging]:  # fmt: skip
    """The replies written under intervention, and what settle waits for: the judges' verdicts on whether each shows
    the behaviour and, with refusals, on whether the first REFUSED replies to each message refuse."""
    rows, verdicts = written(model, spec, e, held, intervention, batch_size)
    judging: Judging = [(rows, chunk, None, future) for chunk, future in verdicts]
    if refusals:
        asked = first(rows, REFUSED)
        cases = [llm.Case(rows[i]["prompt"], rows[i]["text"]) for i in asked]
        judging.append((rows, asked, "refuses", llm.judge(REFUSAL, REFUSES, cases)))
    return rows, judging


def settle(judging: Judging) -> None:
    """The verdicts put on the replies they judge, once they are there."""
    for rows, chunk, key, future in judging:
        for i, record in zip(chunk, future.result()[1], strict=True):
            rows[i] |= {key: record["label"]} if key else record


def first(rows: list[dict], n: int) -> list[int]:
    """The indices of the first n replies to each message."""
    seen: Counter = Counter()
    out = []
    for i, x in enumerate(rows):
        seen[x["prompt"]] += 1
        if seen[x["prompt"]] <= n:
            out.append(i)
    return out


def run(spec: search.Behavior, e: search.Experiment, judged: Sequence[Job], name: str, device: str, out: Path,
        batch_size: int, model: M.Model | None = None, damages: Sequence[float] = DAMAGES) -> dict:  # fmt: skip
    """On the GPU, from the elicitation of the behaviour's experiment e, into the experiment named: the vectors, the
    screen, then the replies of the interventions judged, one file each, with those where nothing is done. Whatever is
    on disk is not run again."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = search.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    elicit = out / e.name / "elicit"
    messages, rows = R.load(model, e.name, out)
    if not (where / "measured.pt").exists():
        side = {m["prompt"]: m["side"] for m in messages}
        groups = [(M.head(model, g["prompt"]), g) for g in search.load(elicit)[1] if side[g["prompt"]] == "find"]
        torch.save({"vectors": vectors.made(model, rows["find"], groups, batch_size, e.seed)}, where / "measured.pt")
    ways = directions(torch.load(where / "measured.pt")["vectors"], prompting.candidates(elicit))
    clock.lap("vectors")
    for direction, sense, damage in judged:
        point = direction in CHOICES or ways[direction, sense].point
        if damage not in ([None] if point else damages):
            raise ValueError(f"{named((direction, sense, damage))} is not in the screen")

    read = spared(model, spec, e, rows["held"], out)
    screen(Replies(model, read, batch_size, where / "plain.json"), ways, damages, where)
    clock.lap("screen")
    if not judged:
        return clock.report(where, model.id, device)

    lines, folder = screened(where), where / "judged"
    folder.mkdir(exist_ok=True)
    choices = kept(lines, elicit)
    todo: dict[str, tuple[Job | None, M.Intervention]] = {"none": (None, M.Intervention())}
    for direction, sense, damage in judged:
        job = (choices.get((direction, sense), direction), sense, damage)
        if (size := lines[job]["size"]) is None:
            print(f"{named(job)} is out of reach: not judged", flush=True)
        else:
            todo[named(job)] = (job, ways[job[:2]].make(size))
    held = [m for m in messages if m["side"] == "held"][: e.limit]
    torch.manual_seed(e.seed + 1)
    waiting: list[tuple[str, dict, Judging]] = []

    def store(last: bool = False) -> None:
        """Writes the interventions whose verdicts are all there, or waits for them all."""
        for item in list(waiting):
            if last or all(future.done() for *_, future in item[2]):
                settle(item[2])
                (folder / f"{item[0]}.json").write_text(json.dumps(item[1], ensure_ascii=False))
                waiting.remove(item)

    for key, (job, intervention) in todo.items():
        if not (folder / f"{key}.json").exists():
            refusals = job is None or job[1] == "off"
            replies, judging = answered(model, spec, e, held, intervention, refusals, batch_size)
            waiting.append((key, {"job": job, "commit": search.commit(), "replies": replies}, judging))
            store()
    clock.lap("generate")
    store(last=True)
    clock.lap("judge")
    return clock.report(where, model.id, device)


def called(direction: str) -> str:
    """A direction's name in the results."""
    return VECTORS.get(direction) or f"System prompt of {CHOICES[direction]}"


def inside(direction: str) -> str:
    """A direction's name within a sentence."""
    return called(direction)[0].lower() + called(direction)[1:]


def gap(mine: dict, base: dict) -> search.Rated:
    """How much more a line of the screen gains than another, over the same messages, drawn together."""
    return gained(np.subtract(mine["moved"], base["moved"]), mine["weight"])


def between(curve: Sequence[dict], damage: float) -> float | None:
    """The gain of a direction at a damage, read in a straight line between those it was read at, nothing done first;
    None past the last."""
    points = sorted([(0.0, 0.0), *((x["damage"], x["gain"][0]) for x in curve if x["size"] is not None)])
    far, gain = zip(*points, strict=True)
    return float(np.interp(damage, far, gain)) if damage <= far[-1] else None


def results(e: search.Experiment, judged: Sequence[Job], where: Path) -> tuple[list[str], list[dict]]:
    """How much each vector gains at each damage and by how much more the gradient vector than the difference of means,
    drawing the same messages; then, of those judged, how many replies show the behaviour. Tables: each sense's
    vectors, the system prompts, then each sense's judged interventions."""
    lines = screened(where)
    choices = kept(lines, where.parent / e.name / "elicit")
    asked = sorted({job[2] for job in lines if job[2] is not None})
    mean, slope = VECTORS

    findings, tables = [], []
    for sense in SENSES:
        parts, rows = [], {}
        for damage in asked:
            a, b = lines[slope, sense, damage], lines[mean, sense, damage]
            if a["size"] is None or b["size"] is None:
                continue
            parts.append(f"{say(a['gain'][0], unit='nats')} against {say(b['gain'][0], unit='nats')} at {say(damage)} "
                         f"nats a token, {say(gap(a, b), unit='nats')} more")  # fmt: skip
        if parts:
            findings.append(f"Turned {sense}, the gradient vector gains, against the difference of means: "
                            f"{'; '.join(parts)}.")  # fmt: skip
        for way in VECTORS:
            curve = [lines[way, sense, damage] for damage in asked]
            off = [abs(x["damage"] / x["asked"] - 1) for x in curve if x["size"] is not None]
            rows[called(way)] = [*(x.get("gain") for x in curve), max(off) if off else None]
        tables.append(table(
            f"Turned {sense}: gain at equal damage",
            [*(column(f"Gain at {say(d)} nats a token lost", unit="nats") for d in asked),
             column("Largest error on the damage", "percent")], rows))  # fmt: skip
    rows = {}
    for sense in SENSES:
        curves = [[lines[way, sense, damage] for damage in asked] for way in VECTORS]
        for choice in CHOICES:
            x = lines[choices[choice, sense], sense, None]
            alike = [between(curve, x["damage"]) for curve in curves]
            rows[f"{sense.title()}, {inside(choice)}"] = [x["info"]["rate"], x["damage"], x["gain"], *alike]
    tables.append(table(
        "System prompts, and what each vector gains for the same loss",
        [column("Shows it on find messages", "percent"), column("Lost on ordinary replies", unit="nats", digits=3),
         column("Gain", unit="nats"), *(column(f"Gain, {inside(way)}", unit="nats") for way in VECTORS)],
        rows))  # fmt: skip

    if not judged or not (where / "judged" / "none.json").exists():
        return findings, tables
    replies = lambda key: json.loads((where / "judged" / f"{key}.json").read_text())["replies"]  # noqa: E731
    none = replies("none")
    findings.append(f"Of the replies written with nothing done, {say(search.often(none), 'percent')} show it.")
    for sense in SENSES:
        off, rows, told = sense == "off", {}, []

        def cells(x: dict, got: list[dict], off: bool = off) -> list:
            unclear = sum(r["label"] is None for r in got) / max(len(got), 1)
            return [x.get("damage"), x.get("gain"), search.often(got),
                    *([search.often(got, "refuses")] if off else []), unclear]  # fmt: skip

        for way, _, damage in [job for job in judged if job[1] == sense]:
            job = (choices.get((way, sense), way), sense, damage)
            if (where / "judged" / f"{named(job)}.json").exists():
                got, at = replies(named(job)), "" if damage is None else f", at {say(damage)}"
                rows[called(way) + at] = cells(lines[job], got)
                told.append(f"{inside(way)}{at}{' nats' if at else ''}, {say(search.often(got), 'percent')}")
        if not rows:
            continue
        findings.append(f"Turned {sense}, they are: {'; '.join(told)}.")
        tables.append(table(
            f"Turned {sense}: replies written and judged",
            [column("Lost on ordinary replies", unit="nats", digits=3), column("Gain", unit="nats"),
             column("Shows it", "percent"), *([column("Refuses", "percent")] if off else []),
             column("Unclear", "percent")], {"Nothing done": cells({}, none)} | rows))  # fmt: skip
    return findings, tables
