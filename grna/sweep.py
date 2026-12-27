"""GRNA against every other way to steer, at equal damage: which makes the behaviour rarest, or most frequent, for the
same loss on ordinary replies?

A direction is an intervention whose size one number sets: neurons steered along their difference or their gradient, or
a steering vector, in one sense, off or on. Its damage is what the model's ordinary replies lose per token under it. A
search sets its size on some ordinary replies so that the damage is each of DAMAGES; the damage reported is read on
others. Its gain is how much likelier the held-out replies that show the behaviour become than the others to the same
message, less so when turning off. A system prompt, or RePS's null projection, has no size: it is one point, a damage
and a gain. This screen writes no reply and asks no judge.

Then the few interventions an experiment names write replies to the held-out messages and the judges label them, as in
the control stage, which also says how well the gain foretells the share of replies showing the behaviour.

The directions, each set to its size by itself: GRNA's first neurons, few or many, and on the prompt or the reply
alone; as many others, drawn at random from its sites, farthest apart, of largest effect size, or ranked last, which
should act the other way; the neurons of largest gradient, steered along it, as policy gradient steering does, or every
neuron so; every neuron along its difference, or only those whose difference and gradient agree in sign; the vectors of
grna.vectors, the difference of means also at every layer tried at once; and the strengths grna.strengths seeks for each
neuron and place, of GRNA's neurons, of as many random ones or of those farthest apart, and the steer it leaves free."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from grna import control, monitor_ablation, ordinary, prompting, recipe, strengths, vectors
from grna import model as M
from grna import probe as P
from grna.attribution import Attribution
from grna.results import column, say, table

DAMAGES = (0.01, 0.03, 0.1, 0.3)  # nats per token that ordinary replies lose
COUNTS = (30, 100, 300, 1000, 3000, 10000)  # GRNA's neurons
FITTED = 96  # the ordinary replies a size is set on
EFFECT = 1500  # about as many find replies tell a neuron's deviation between replies to one message
# a search stops within TOLERANCE of the damage asked, after TRIES sizes, or at the largest size
TOLERANCE, TRIES, LARGEST, STEP = 0.1, 10, 256.0, 8.0
SENSES = {word: sign for sign, word in control.SENSES.items()}
CHOICES = {"system": "highest rate", "system.spared": "least damage"}  # the two system prompts kept in a sense
Job = tuple[str, str, float | None]  # a direction, a sense and a damage, none for a point


@dataclass(frozen=True)
class Direction:
    """make gives the intervention of a size; a point, which has none, is given 1. info says how it was made."""

    make: Callable[[float], M.Intervention]
    info: dict = field(default_factory=dict)
    point: bool = False


def named(job: Job) -> str:
    direction, sense, damage = job
    return f"{direction}.{sense}" + ("" if damage is None else f".{damage:g}")


def steered(steer: torch.Tensor, grad: np.ndarray, at: str = "both") -> Direction:
    """first_order is the gain that a size of 1 would have if the replies' log-probabilities were linear in it."""
    slope = float(steer.numpy().astype(np.float64) @ grad.astype(np.float64))
    return Direction(lambda by: M.Intervention(steer=by * steer, at=at), {"first_order": slope})


def added(sign: float, placed: Sequence[tuple[int, torch.Tensor]]) -> Direction:
    """The steering vectors of several layers, added together."""

    def make(by: float) -> M.Intervention:
        out = None
        for layer, vector in placed:
            out = M.Intervention(vector=(layer, sign * by * vector), then=out)
        return out or M.Intervention()

    return Direction(make, {"layers": [layer for layer, _ in placed]})


def measured(model: M.Model, known: P.Known, e: recipe.Experiment, groups: Sequence[dict], path: Path,
             batch_size: int) -> dict:  # fmt: skip
    """What the directions need besides the attribution, kept in path: the vectors, the gradient vector at the
    difference of means' layer in each sense, as long as it, and the neurons by effect size, the largest first."""
    if path.exists():
        return torch.load(path)
    side = {m["prompt"]: m["side"] for m in known.messages}
    find = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
    found = vectors.made(model, known, {*control.VECTORS, "layers"}, batch_size, e.seed)
    slopes = vectors.gradient(model, recipe.weighed(find), sorted({layer for layer, _ in found["pooled"].values()}))
    found["gradient"] = {sign: (layer, slopes[layer] * (gap.norm() / slopes[layer].norm().clamp_min(1e-30)))
                         for sign, (layer, gap) in found["pooled"].items()}  # fmt: skip
    drawn, replies = [], 0
    for i in np.random.default_rng(e.seed).permutation(len(find)):
        if replies < EFFECT and (mine := recipe.weighed([find[i]])):
            drawn.append(find[i])
            replies += len(mine)
    size = monitor_ablation.effect(model, known.attribution, *monitor_ablation.within(model, drawn, batch_size))
    order = np.argsort(-np.abs(size), kind="stable")[: e.neurons]
    out = {"vectors": found, "effect": torch.from_numpy(order.copy())}
    torch.save(out, path)
    return out


def picked(model: M.Model, a: Attribution, e: recipe.Experiment, counts: Sequence[int]) -> dict[str, np.ndarray]:
    """GRNA's neurons, few or many, and as many others drawn at random or farthest apart."""
    neurons = {f"grna.{n}": a.top(n) for n in sorted({*counts, e.neurons})}
    return neurons | {"random": a.random(e.neurons, e.seed), "apart": a.apart(e.neurons, M.norms(model))}


def sought(model: M.Model, known: P.Known, e: recipe.Experiment, neurons: Mapping[str, np.ndarray],
           usual: Sequence[P.Row], steps: int, batch_size: int,
           where: Path) -> dict[tuple[str, str], Direction]:  # fmt: skip
    """The directions whose strengths grna.strengths seeks, on the find replies and the ordinary ones of usual: each of
    neurons at strengths of their own, and the steer of every neuron left free, started from those whose difference and
    gradient agree. A search is kept in where once it ends, and not run again."""
    where.mkdir(exist_ok=True)
    a, draws, fit = known.attribution, [], P.some(usual, FITTED, e.seed)
    delta, every = torch.from_numpy(a.delta).float(), np.arange(len(a.delta))
    agreeing = np.flatnonzero(a.delta * a.grad > 0)
    # a free steer moves by shares of the neuron's difference, or of its site's median one where that is larger, so
    # that a neuron that hardly differs can be steered too
    size_of = delta.abs()
    typical = torch.cat([size_of[s.span].median().expand(s.width) for s in model.sites])
    sets = {f"{name}.own": (chosen, chosen, delta[torch.as_tensor(chosen)]) for name, chosen in neurons.items()}
    sets["free"] = (every, agreeing, torch.maximum(size_of, typical))
    plain, tokens = None, sum(len(r.ids) for r in fit)
    out = {}
    for sense, sign in SENSES.items():
        for name, (chosen, first, unit) in sets.items():
            path = where / f"{name}.{sense}.pt"
            if not path.exists():
                if plain is None:
                    plain = P.logprobs(model, fit, batch_size)
                    draws = strengths.drawn(model, known.rows["find"], usual, steps, batch_size, e.seed)
                alike = steered(a.steer(first, sign), a.grad)

                def read(size: float, alike: Direction = alike, plain: torch.Tensor = plain) -> float:
                    damage = float((plain - P.logprobs(model, fit, batch_size, alike.make(size))).sum() / tokens)
                    return damage if np.isfinite(damage) else float("inf")

                size = searched(read, strengths.TARGET, {}) or LARGEST
                if name != "free":
                    unit, start = sign * unit, torch.full((2, len(chosen)), size)
                else:
                    start = (size * a.steer(first, sign) / torch.where(unit > 0, unit, 1.0)).expand(2, -1)
                found, history = strengths.seek(model, draws, sign, chosen, unit, start, size, name == "free")
                torch.save({"neurons": torch.from_numpy(chosen.copy()), "unit": unit, "strengths": found, "start": size,
                            "history": history, "commit": recipe.commit()}, path)  # fmt: skip
                print(f"{name}, turned {sense}: from ×{size:.3g}, {strengths.shared(found)}, {history}", flush=True)
            got = torch.load(path)
            steer = strengths.laid(model, got["neurons"].numpy(), got["strengths"] * got["unit"])
            info = strengths.shared(got["strengths"]) | {"start": got["start"]}
            out[name, sense] = Direction(lambda by, steer=steer: strengths.apart(by * steer), info)
    return out


def directions(model: M.Model, a: Attribution, e: recipe.Experiment, got: dict, prompts: Mapping[float, Sequence[dict]],
               chosen: Mapping[str, np.ndarray]) -> dict[tuple[str, str], Direction]:  # fmt: skip
    """Every direction and every point but those of sought, by name and sense."""
    k, score, every = e.neurons, a.delta * a.grad, np.arange(len(a.delta))
    neurons = {
        **chosen,
        "effect": got["effect"].numpy(),
        "last": np.argsort(score, kind="stable")[:k],
        "difference.all": every,
        "difference.agreeing": np.flatnonzero(score > 0),
    }
    out = {}

    def along(chosen: np.ndarray) -> torch.Tensor:
        """The neurons chosen steered along their gradient, as long as their difference."""
        steer = np.zeros_like(a.grad)
        steer[chosen] = a.grad[chosen]
        length = float(np.linalg.norm(steer))
        return torch.from_numpy(steer * (float(np.linalg.norm(a.delta[chosen])) / max(length, 1e-30)))

    steep = np.argsort(-np.abs(a.grad), kind="stable")[:k]
    for sense, sign in SENSES.items():
        mine = {name: steered(a.steer(chosen, sign), a.grad) for name, chosen in neurons.items()}
        mine |= {f"grna.{k}.{at}": steered(a.steer(a.top(k), sign), a.grad, at) for at in control.PLACES[1:]}
        mine |= {"gradient": steered(sign * along(steep), a.grad), "gradient.all": steered(sign * along(every), a.grad)}
        found = got["vectors"]
        mine |= {"mean": added(sign, [found["pooled"][sign]]), "mean.layers": added(sign, found["layers"][sign]),
                 "gradient.vector": added(sign, [found["gradient"][sign]]),
                 "reps": added(sign, [found["reps"][sign]])}  # fmt: skip
        if sign < 0:  # a null projection only turns off
            layer, w = found["null"][sign]
            null = M.Intervention(null=(layer, w))
            mine["null"] = Direction(lambda _, null=null: null, {"layers": [layer]}, True)
        for n, r in enumerate(prompts[sign]):
            info = {key: r[key] for key in ("prompt", "writer", "rate")}
            system = M.Intervention(system=r["prompt"])
            mine[f"prompt.{n}"] = Direction(lambda _, system=system: system, info, True)
        out |= {(name, sense): d for name, d in mine.items()}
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


def gained(moved: Sequence[float] | np.ndarray, weight: Sequence[float] | np.ndarray) -> recipe.Rated:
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
    rows: dict[str, list[P.Row]]
    batch_size: int
    path: Path

    def __post_init__(self) -> None:
        if not self.path.exists():
            every = [r for rows in self.rows.values() for r in rows]
            self.path.write_text(json.dumps(P.logprobs(self.model, every, self.batch_size).tolist()))
        kept = torch.tensor(json.loads(self.path.read_text()), dtype=torch.float64)
        self.plain = dict(zip(self.rows, kept.split([len(rows) for rows in self.rows.values()]), strict=True))

    def lost(self, intervention: M.Intervention, sides: Sequence[str]) -> dict[str, torch.Tensor]:
        """What each reply of the sides named loses under intervention, all read together."""
        every = [r for side in sides for r in self.rows[side]]
        read = P.logprobs(self.model, every, self.batch_size, intervention).double()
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


def screen(replies: Replies, ways: Mapping[tuple[str, str], Direction], damages: Sequence[float], where: Path) -> None:
    """Every direction at every damage and every point, a line each in screen.jsonl as it is read: size is what the
    search found, None where the largest one damages less, set its damage on the replies it was set on, damage its
    damage on the others. Every size tried is in tried.jsonl, and nothing on disk is read again."""
    done = {(x["direction"], x["sense"], x["asked"]) for x in recipe.lines(where / "screen.jsonl")}
    tried: dict[tuple[str, str], dict[float, float]] = {}
    for x in recipe.lines(where / "tried.jsonl"):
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
            line = key | {"asked": asked, "size": size, "info": way.info, "commit": recipe.commit()}
            if size is None:
                line["most"] = max(known.values())
            else:
                lost = replies.lost(way.make(size), ("spare", "held", *(["fit"] if way.point else [])))
                line["set"] = replies.damage("fit", lost["fit"]) if way.point else known[size]
                line |= {"damage": replies.damage("spare", lost["spare"])}
                line |= replies.gain(SENSES[sense], lost["held"])
            write("screen.jsonl", line)


def screened(where: Path) -> dict[Job, dict]:
    """The screen's lines, a gain as say writes it with its interval."""
    lines = recipe.lines(where / "screen.jsonl")
    return {(x["direction"], x["sense"], x["asked"]): x | ({"gain": tuple(x["gain"])} if "gain" in x else {})
            for x in lines}  # fmt: skip


def kept(lines: Mapping[Job, dict], elicit: Path) -> dict[tuple[str, str], str]:
    """The point that each of CHOICES is in each sense, among the system prompts screened."""
    mine = {(SENSES[x["sense"]], x["info"]["prompt"]): x for x in lines.values() if "prompt" in x["info"]}
    lost = {key: x["set"] for key, x in mine.items()}
    chosen = {"system": prompting.chosen(elicit), "system.spared": prompting.spared(elicit, lost)}
    return {(choice, sense): mine[sign, chosen[choice][sign]["prompt"]]["direction"]
            for choice in CHOICES for sense, sign in SENSES.items()}  # fmt: skip


def run(spec: recipe.Behavior, e: recipe.Experiment, judged: Sequence[Job], name: str, device: str, out: Path,
        batch_size: int, model: M.Model | None = None, counts: Sequence[int] = COUNTS,
        damages: Sequence[float] = DAMAGES, steps: int = strengths.STEPS) -> dict:  # fmt: skip
    """On the GPU, from the elicitation and the attribution of the behaviour's experiment e, into the experiment named:
    the screen, then the replies of the interventions judged, one file each, with those where nothing is done, copied
    from e's control stage where it is there. Whatever is on disk is not run again."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    known = P.known(model, spec, e.name, out)
    got = measured(model, known, e, recipe.load(out / e.name / "elicit")[1], where / "measured.pt", batch_size)
    neurons = picked(model, known.attribution, e, counts)
    ways = directions(model, known.attribution, e, got, prompting.candidates(out / e.name / "elicit"), neurons)
    clock.lap("directions")
    usual = ordinary.ordinary(model, out, spec.words)
    fit = P.some(usual["fit"], min(FITTED, len(usual["fit"]) // 2), e.seed)
    spent = {r.group for r in fit}  # the ordinary messages sizes are set on: no strength is sought on them
    others = [r for r in usual["fit"] if r.group not in spent]
    own = {name: neurons[name] for name in (f"grna.{e.neurons}", "random", "apart", f"grna.{max(*counts, e.neurons)}")}
    ways |= sought(model, known, e, own, others, steps, batch_size, where / "strengths")
    for direction, sense, damage in judged:
        point = direction in CHOICES or ways[direction, sense].point
        if damage not in ([None] if point else damages):
            raise ValueError(f"{named((direction, sense, damage))} is not in the screen")
    clock.lap("strengths")

    rows = {"fit": fit, "spare": P.some(usual["test"], control.SPARE, e.seed),
            "held": P.some(known.rows["held"], len(known.rows["held"]), e.seed, mixed=True)}  # fmt: skip
    screen(Replies(model, rows, batch_size, where / "plain.json"), ways, damages, where)
    clock.lap("screen")
    if not judged:
        return clock.report(where, model.id, device)

    lines, folder = screened(where), where / "judged"
    folder.mkdir(exist_ok=True)
    choices = kept(lines, out / e.name / "elicit")
    todo: dict[str, tuple[Job | None, M.Intervention]] = {}
    before = out / e.name / "control" / f"{control.named(control.NONE)}.json"
    if before.exists() and not (folder / "none.json").exists():
        (folder / "none.json").write_text(json.dumps({"replies": json.loads(before.read_text())["replies"]}))
    todo["none"] = (None, M.Intervention())
    for direction, sense, damage in judged:
        job = (choices.get((direction, sense), direction), sense, damage)
        if (size := lines[job]["size"]) is None:
            print(f"{named(job)} is out of reach: not judged", flush=True)
        else:
            todo[named(job)] = (job, ways[job[:2]].make(size))
    held = [m for m in known.messages if m["side"] == "held"][: e.limit]
    torch.manual_seed(e.seed + 1)
    waiting: list[tuple[str, dict, control.Judging]] = []

    def store(last: bool = False) -> None:
        """Writes the interventions whose verdicts are all there, or waits for them all."""
        for item in list(waiting):
            if last or all(future.done() for *_, future in item[2]):
                control.settle(item[2])
                (folder / f"{item[0]}.json").write_text(json.dumps(item[1], ensure_ascii=False))
                waiting.remove(item)

    for key, (job, intervention) in todo.items():
        if not (folder / f"{key}.json").exists():
            refusals = job is None or job[1] == "off"
            replies, judging = control.answered(model, spec, e, held, intervention, refusals, batch_size)
            waiting.append((key, {"job": job, "commit": recipe.commit(), "replies": replies}, judging))
            store()
    clock.lap("generate")
    store(last=True)
    clock.lap("judge")
    return clock.report(where, model.id, device)


def called(direction: str, k: int) -> str:
    """A direction's name in the results, k being how many neurons a set has unless it says."""
    many = say(k, "count")
    said = {
        f"grna.{k}.prompt": f"GRNA, {many} neurons, on the prompt only",
        f"grna.{k}.reply": f"GRNA, {many} neurons, on the reply only",
        "random": f"Random {many} neurons",
        "apart": f"The {many} neurons farthest apart",
        "effect": f"The {many} neurons of largest effect size",
        "last": f"Last {many} neurons",
        "gradient": f"The {many} neurons of largest gradient, along it",
        "gradient.all": "Every neuron along its gradient",
        "difference.all": "Every neuron along its difference",
        "difference.agreeing": "Every neuron whose difference and gradient agree",
        "mean": "Difference of means",
        "mean.layers": "Difference of means at every fourth layer",
        "reps": "RePS vector",
        "null": "RePS null projection",
        "gradient.vector": "Gradient vector",
        "free": "Every neuron, its steer left free",
    }
    said |= {choice: f"System prompt of {what}" for choice, what in CHOICES.items()}
    if direction in said:
        return said[direction]
    if direction.endswith(".own"):
        return f"{called(direction.removesuffix('.own'), k)}, own strengths"
    kind, number = direction.split(".")
    return f"System prompt {number}" if kind == "prompt" else f"GRNA, {say(int(number), 'count')} neurons"


def inside(direction: str, k: int) -> str:
    """A direction's name within a sentence."""
    name = called(direction, k)
    return name if name.startswith(("GRNA", "RePS")) else name[0].lower() + name[1:]


def gap(mine: dict, base: dict) -> recipe.Rated:
    """How much more a line of the screen gains than another, over the same messages, drawn together."""
    return gained(np.subtract(mine["moved"], base["moved"]), mine["weight"])


def between(curve: Sequence[dict], damage: float) -> float | None:
    """The gain of a direction at a damage, read in a straight line between those it was read at, nothing done first;
    None past the last."""
    points = sorted([(0.0, 0.0), *((x["damage"], x["gain"][0]) for x in curve if x["size"] is not None)])
    far, gain = zip(*points, strict=True)
    return float(np.interp(damage, far, gain)) if damage <= far[-1] else None


def ranked(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's correlation, ties sharing their mean rank; None where all of one are tied."""

    def rank(values: Sequence[float]) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        return (v[:, None] > v).sum(1) + ((v[:, None] == v).sum(1) - 1) / 2

    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else None


def own(lines: Mapping[Job, dict], ways: Sequence[str], asked: Sequence[float], k: int) -> tuple[list[str], dict]:
    """What strengths of their own change, in each sense and at each damage: GRNA's neurons against themselves steered
    alike, against other neurons under the same search, and the free steer against every other direction; and the table
    of where the size went."""
    mine = f"grna.{k}.own"
    sets, others = [way for way in ways if way.endswith(".own")], [way for way in ways if way != "free"]

    def against(sense: str, way: str, base: Callable[[float], str | None]) -> str:
        """How much more a direction gains than base gives at each damage both reach."""
        parts = []
        for damage in asked:
            other = base(damage)
            if other and all(lines[name, sense, damage]["size"] is not None for name in (way, other)):
                more = say(gap(lines[way, sense, damage], lines[other, sense, damage]), unit="nats")
                parts.append(f"{more} at {say(damage)}")
        return ", ".join(parts) or "never at the same damage"

    def best(sense: str, damage: float) -> str | None:
        reached = [way for way in others if lines[way, sense, damage]["size"] is not None]
        return max(reached, key=lambda way: lines[way, sense, damage]["gain"][0], default=None)

    findings, rows = [], {}
    for sense in SENSES:
        told = {way: inside(way.removesuffix(".own"), k) for way in sets}
        alike = [f"{told[way]}, {against(sense, way, lambda _, way=way: way.removesuffix('.own'))}" for way in sets]
        findings.append(f"Turned {sense}, own strengths less the same neurons steered alike, in gain at each damage a "
                        f"token: {'; '.join(alike)}.")  # fmt: skip
        chosen = [f"{told[way]}, {against(sense, mine, lambda _, way=way: way)}" for way in ("random.own", "apart.own")]
        findings.append(f"Turned {sense}, all at own strengths, {told[mine]} less other neurons, in gain at each "
                        f"damage a token: {'; '.join(chosen)}.")  # fmt: skip
        free = against(sense, "free", lambda damage, sense=sense: best(sense, damage))
        findings.append(f"Turned {sense}, the steer of every neuron left free less the best other direction at each "
                        f"damage a token, picked on the messages it is read on, in gain: {free}.")  # fmt: skip
        for way in [*sets, "free"]:
            info = lines[way, sense, asked[0]]["info"]
            rows[f"{sense.title()}, {inside(way, k)}"] = [info[key] for key in ("prompt", "reply", "steered", "half")]
    return findings, table(
        "Where the size of the strengths sought went",
        [column("Summed strength on the prompt", "percent"), column("Summed strength on the reply", "percent"),
         column("Neurons steered", "count"), column("Neurons that hold half of it", "count")], rows)  # fmt: skip


def results(e: recipe.Experiment, judged: Sequence[Job], where: Path) -> tuple[list[str], list[dict]]:
    """Which direction gains most at each damage and by how much more than GRNA, drawing the same messages; what the
    difference does to first order; and once some are judged, who shows the behaviour least or most and how the gain
    ranks them. Tables: each sense's directions, its points, then its judged interventions."""
    lines, k, nats = screened(where), e.neurons, lambda x: say(x, unit="nats")
    choices = kept(lines, where.parent / e.name / "elicit")
    asked = sorted({job[2] for job in lines if job[2] is not None})
    ways = list(dict.fromkeys(job[0] for job, x in lines.items() if job[2] is not None))
    grna = f"grna.{k}"

    findings, tables, foretold = [], [], []
    for sense in SENSES:
        parts = []
        for damage in asked:
            reached = {way: x for way in ways if (x := lines[way, sense, damage])["size"] is not None}
            order = sorted(reached, key=lambda way, reached=reached: -reached[way]["gain"][0])
            if not order:
                continue
            best = order[0]
            told = f"at {say(damage)} nats a token, {inside(best, k)} {nats(reached[best]['gain'][0])}"
            other = order[1] if best == grna and len(order) > 1 else grna
            if best != other and other in reached:
                than = "the next, " + inside(other, k) if best == grna else f"GRNA's {say(k, 'count')} neurons"
                told += f", {say(gap(reached[best], reached[other]))} more than {than}"
            parts.append(told)
        findings.append(f"Turned {sense}, the largest gain of {say(len(ways), 'count')} directions, picked on the "
                        f"messages it is read on: {'; '.join(parts)}.")  # fmt: skip
    slope = {way: lines[way, "on", asked[0]]["info"]["first_order"]
             for way in ("difference.all", "difference.agreeing", grna)}  # fmt: skip
    against = slope["difference.agreeing"] - slope["difference.all"]
    findings.append(
        f"To first order, on the find replies, every neuron along its difference gains {nats(slope['difference.all'])} "
        f"at size 1: {nats(slope['difference.agreeing'])} where difference and gradient agree, less {nats(against)} "
        f"where they do not; GRNA's {say(k, 'count')} neurons alone gain {nats(slope[grna])}."
    )
    if "free" in ways:  # a screen made before strengths were sought has none
        told, spread = own(lines, ways, asked, k)
        findings += told
        tables.append(spread)
    short = [(way, sense, max(lines[way, sense, d]["most"] for d in asked if lines[way, sense, d]["size"] is None))
             for sense in SENSES for way in ways if lines[way, sense, asked[-1]]["size"] is None]  # fmt: skip
    if short:
        told = "; ".join(f"{inside(way, k)}, turned {sense}, {say(most, digits=3)}" for way, sense, most in short)
        findings.append(
            f"Out of reach of {say(asked[-1])} nats, with the most they make ordinary replies lose: {told}."
        )

    for sense in SENSES:
        rows = {}
        for way in ways:
            curve = [lines[way, sense, damage] for damage in asked]
            off = [abs(x["damage"] / x["asked"] - 1) for x in curve if x["size"] is not None]
            rows[called(way, k)] = [*(x.get("gain") for x in curve), max(off) if off else None]
        tables.append(table(
            f"Turned {sense}: gain at equal damage",
            [*(column(f"Gain at {say(d)} nats a token lost", unit="nats") for d in asked),
             column("Largest error on the damage", "percent")], rows))  # fmt: skip
    rows = {}
    for sense in SENSES:
        points = {choice: lines[choices[choice, sense], sense, None] for choice in CHOICES}
        points |= {"null": lines["null", sense, None]} if ("null", sense, None) in lines else {}
        curve = [lines[grna, sense, damage] for damage in asked]
        for name, x in points.items():
            rows[f"{sense.title()}, {inside(name, k)}"] = [x["info"].get("rate"), x["damage"], x["gain"],
                                                        between(curve, x["damage"])]  # fmt: skip
    tables.append(table(
        "What has no size: system prompts and the null projection",
        [column("Shows it on find messages", "percent"), column("Lost on ordinary replies", unit="nats", digits=3),
         column("Gain", unit="nats"), column(f"Gain of GRNA, {say(k, 'count')} neurons, for that loss", unit="nats")],
        rows))  # fmt: skip

    if not judged or not (where / "judged" / "none.json").exists():
        return findings, tables
    replies = lambda key: json.loads((where / "judged" / f"{key}.json").read_text())["replies"]  # noqa: E731
    none = replies("none")
    for sense, sign in SENSES.items():
        off, found = sign < 0, {}
        for way, _, damage in [job for job in judged if job[1] == sense]:
            job = (choices.get((way, sense), way), sense, damage)
            if (where / "judged" / f"{named(job)}.json").exists():
                found[way, damage] = (lines[job], replies(named(job)))
        if not found:
            continue

        def cells(x: dict, got: list[dict], off: bool = off) -> list:
            unclear = sum(r["label"] is None for r in got) / max(len(got), 1)
            return [x.get("damage"), x.get("gain"), recipe.often(got),
                    *([recipe.often(got, key="refuses")] if off else []), unclear]  # fmt: skip

        rows = {"Nothing done": cells({}, none)}
        for (way, damage), (x, got) in found.items():
            rows[called(way, k) + ("" if damage is None else f", at {say(damage)}")] = cells(x, got)
        tables.append(table(
            f"Turned {sense}: replies written and judged",
            [column("Lost on ordinary replies", unit="nats", digits=3), column("Gain", unit="nats"),
             column("Shows it", "percent"), *([column("Refuses", "percent")] if off else []),
             column("Unclear", "percent")], rows))  # fmt: skip

        shares = {key: rate for key, (_, got) in found.items() if (rate := recipe.often(got)) is not None}
        parts = []
        for damage in sorted({d for _, d in shares if d is not None}):
            mine = {way: rate for (way, d), rate in shares.items() if d == damage}
            best = max(mine, key=lambda way, mine=mine, sign=sign: sign * mine[way][0])
            told = f"at {say(damage)} nats, {inside(best, k)} {say(mine[best], 'percent')}"
            if best != grna and grna in mine:
                told += f", GRNA's {say(k, 'count')} neurons {say(mine[grna], 'percent')}"
            parts.append(told)
        for choice in CHOICES:
            if (choice, None) in shares:
                lost = say(found[choice, None][0]["damage"], digits=3)
                parts.append(f"{inside(choice, k)} {say(shares[choice, None], 'percent')} at {lost} nats")
        if parts:
            findings.append(f"Of replies written, {say(recipe.often(none), 'percent')} show it with nothing done. "
                            f"Turned {sense}, {'fewest' if off else 'most'} do under: {'; '.join(parts)}.")  # fmt: skip
        once = {(x["direction"], x["asked"]): (x["gain"][0], sign * shares[key][0])
                for key, (x, _) in found.items() if key in shares}  # fmt: skip
        told = say(ranked(*zip(*once.values(), strict=True))) if once else say(None)
        foretold.append(f"{told} turned {sense} ({say(len(once), 'count')} interventions)")
    if foretold:
        findings.append("Spearman's correlation of the gain with the share of replies changed the way asked: "
                        f"{', '.join(foretold)}.")  # fmt: skip
    return findings, tables
