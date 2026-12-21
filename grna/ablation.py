"""GRNA built again with one choice changed, each steered off and on over the behaviour's held-out messages: does any
change do better?

GRNA ranks neurons by their difference between replies with and without the behaviour times the gradient of how much
likelier the former are, in groups of replies to one message or one start of a reply, each weighted against its
group's rate. A change is to how replies are weighed (pairs: in each group, as many replies with the behaviour as
without; pooled: every reply alike, whatever its message), to which replies are read (without the starts of replies;
one half of the messages, then the other), to which neurons are taken (both ends: those ranked first by the size of
their score, the negative ones steered against their difference; without query neurons; MLP or attention neurons
alone), to how many are steered, or to where the gradient's steer acts (the reply's tokens alone, the neurons steered
there or at every token).

Strengths do not compare between sets of neurons, so changes meet GRNA at equal effect: what ordinary replies lose,
per token, at the strength showing the behaviour as often as GRNA at ×1, read between the strengths run. GRNA's earlier
run says how far two runs of the same neurons differ."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from grna import control, export, ordinary, recipe
from grna import model as M
from grna import probe as P
from grna.attribution import KINDS, Attribution, relative

STRENGTHS = (1.0, 2.0)  # 1 is where changes are compared; 2 lets a weaker change reach GRNA's effect at 1
Weigh = Callable[[list[bool | None]], list[float]]


@dataclass(frozen=True)
class Variant:
    """The recipe with one choice changed: said is how the page names it, after "GRNA" or a sense. weights is how the
    replies of a group are weighed (relative, pairs or pooled); starts, whether the starts of replies are read; half,
    which half of the messages, None for all; kinds, the kinds of neurons taken; neurons, how many, None for the
    experiment's; ends, whether both ends of the ranking are taken; grad, the positions the gradient's steer acts on,
    and place, those the neurons are steered at (both, or reply)."""

    said: str
    weights: str = "relative"
    starts: bool = True
    half: int | None = None
    kinds: tuple[str, ...] = tuple(KINDS.tolist())
    neurons: int | None = None
    ends: bool = False
    grad: str = "both"
    place: str = "both"


GRNA = "grna"
VARIANTS = {
    GRNA: Variant("GRNA"),
    "pairs": Variant("replies weighed as pairs", weights="pairs"),
    "pooled": Variant("replies pooled over messages", weights="pooled"),
    "no_starts": Variant("without the starts of replies", starts=False),
    "half_a": Variant("one half of the messages", half=0),
    "half_b": Variant("the other half", half=1),
    "ends": Variant("both ends of the ranking", ends=True),
    "no_queries": Variant("without query neurons", kinds=("attn", "mlp")),
    "mlp": Variant("MLP neurons alone", kinds=("mlp",)),
    "attn": Variant("attention neurons alone", kinds=("attn",)),
    "k100": Variant("100 neurons", neurons=100),
    "k300": Variant("300 neurons", neurons=300),
    "k3000": Variant("3,000 neurons", neurons=3000),
    "k10000": Variant("10,000 neurons", neurons=10000),
    "reply": Variant("gradient and steer at the reply alone", grad="reply", place="reply"),
    "reply_grad": Variant("gradient at the reply alone", grad="reply"),
}
# A section of the page: its title, the changes it sets against GRNA, and whether it says which neurons they share
QUESTIONS = (
    ("How replies are weighed", ("pairs", "pooled"), True),
    ("Which replies are read", ("no_starts", "half_a", "half_b"), True),
    ("Which neurons are taken", ("ends", "no_queries", "mlp", "attn"), True),
    ("How many neurons are steered", ("k100", "k300", "k3000", "k10000"), False),
    ("Where the gradient's steer acts", ("reply", "reply_grad"), True),
)


def paired(seed: int) -> Weigh:
    """A group's replies weighed as pairs: as many with the behaviour as without, drawn at random, one each."""
    rng = np.random.default_rng(seed)

    def weigh(labels: list[bool | None]) -> list[float]:
        out = [0.0] * len(labels)
        sides = [[i for i, x in enumerate(labels) if x is kind] for kind in (True, False)]
        for side, weight in zip(sides, (1.0, -1.0), strict=True):
            for i in rng.permutation(side)[: min(map(len, sides))]:
                out[int(i)] = weight
        return out

    return weigh


def pooled(groups: list[tuple[list[int], dict]]) -> Weigh:
    """Every reply weighed alike whatever its group: one with the behaviour, and without it what makes the two
    kinds weigh as much over all groups."""
    labels = [x for _, g in groups for x in recipe.said(g["replies"])]
    less = labels.count(True) / max(labels.count(False), 1)
    return lambda mine: [1.0 if x is True else -less if x is False else 0.0 for x in mine]


def read(v: Variant, groups: list[tuple[list[int], dict]], seed: int) -> tuple[list[tuple[list[int], dict]], Weigh]:
    """The find groups a variant reads and how it weighs their replies. A half holds every other message of a random
    order, with the starts of its replies."""
    prompts = sorted({g["prompt"] for _, g in groups})
    order = np.random.default_rng(seed).permutation(len(prompts))
    half = prompts if v.half is None else {prompts[i] for i in order[v.half :: 2]}
    mine = [(head, g) for head, g in groups if g["prompt"] in half and (v.starts or not g["start"])]
    return mine, {"relative": relative, "pairs": paired(seed), "pooled": pooled(mine)}[v.weights]


def taken(a: Attribution, v: Variant, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The neurons a variant steers, among those of its kinds, and the sense each is steered in, in multiples of its
    difference: the first by score, steered along their difference; with ends the first by the size of their score,
    those of negative score steered against it."""
    score = a.delta * a.grad
    among = np.flatnonzero(np.isin(a.kind, v.kinds))
    rank = np.abs(score[among]) if v.ends else score[among]
    neurons = among[np.argsort(-rank, kind="stable")[: v.neurons or k]]
    return neurons, np.sign(score[neurons]) if v.ends else np.ones(len(neurons))


def named(key: str, by: float) -> str:
    return f"{key}.{by:g}"


def run(spec: recipe.Behavior, e: recipe.Experiment, name: str, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the elicitation of the behaviour's experiment e, into the experiment named: each variant's
    attribution measured, then its neurons steered off and on at STRENGTHS while the model replies to the held-out
    messages, the replies judged and what ordinary replies lose read, as the control stage does. A variant's strength
    already on disk is not run again."""
    where = out / name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    todo = [(key, sign * strength) for key in VARIANTS for sign in control.SENSES for strength in STRENGTHS]
    todo = [("none", 0.0)] + [job for job in todo if not (where / f"{named(*job)}.json").exists()]
    todo = todo[(where / "none.0.json").exists() :]
    if not todo:
        return clock.report(where, model.id, device)

    messages, groups = recipe.load(out / e.name / "elicit")
    side = {m["prompt"]: m["side"] for m in messages}
    find = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
    measured: dict[tuple, Attribution] = {}

    def attribution(v: Variant) -> Attribution:
        if (v.weights, v.starts, v.half, v.grad) not in measured:
            measured[v.weights, v.starts, v.half, v.grad] = recipe.find(model, spec, e, *read(v, find, e.seed),
                                                                        at=v.grad)[0]  # fmt: skip
        return measured[v.weights, v.starts, v.half, v.grad]

    mine = set(taken(attribution(VARIANTS[GRNA]), VARIANTS[GRNA], e.neurons)[0].tolist())
    found = json.loads((where / "found.json").read_text()) if (where / "found.json").exists() else {}
    steers: dict[tuple[str, float], torch.Tensor | None] = {("none", 0.0): None}
    places = {key: v.place for key, v in VARIANTS.items()} | {"none": "both"}
    for key in dict.fromkeys(key for key, _ in todo if key != "none"):
        a, v = attribution(VARIANTS[key]), VARIANTS[key]
        neurons, senses = taken(a, v, e.neurons)
        steers |= {(key, by): a.steer(neurons, by * senses) for k, by in todo if k == key}
        found[key] = {"groups": a.info["found"]["groups"], "replies": a.info["found"]["replies"],
                      "first": neurons.tolist(), "shared": len(mine & set(neurons.tolist())) / len(neurons),
                      "against": float((senses < 0).mean())}  # fmt: skip
    clock.lap("measure")

    held = [m for m in messages if m["side"] == "held"][: e.limit]
    torch.manual_seed(e.seed + 1)
    got, judging = {}, []
    for job in todo:
        acting = M.Intervention(steer=steers[job], at=places[job[0]])
        rows, verdicts = control.written(model, spec, e, held, acting, batch_size)
        judging += [(rows, chunk, future) for chunk, future in verdicts]
        # "way" is the key every stored file of replies has
        got[job] = {"way": list(job), "commit": recipe.commit(), "replies": rows}
    clock.lap("generate")

    spare = P.some(ordinary.ordinary(model, out, spec.words)["test"], control.SPARE, e.seed)
    plain, tokens = P.logprobs(model, spare, batch_size), sum(len(r.ids) for r in spare)
    for job in todo:
        acting = M.Intervention(steer=steers[job], at=places[job[0]])
        steered = P.logprobs(model, spare, batch_size, acting) if job[0] != "none" else plain
        got[job]["damage"] = float((plain - steered).sum() / tokens)
    clock.lap("read")

    for rows, chunk, future in judging:
        for i, record in zip(chunk, future.result()[1], strict=True):
            rows[i] |= record
    for job in todo:
        (where / f"{named(*job)}.json").write_text(json.dumps(got[job], ensure_ascii=False))
    (where / "found.json").write_text(json.dumps(found))
    clock.lap("judge")
    return clock.report(where, model.id, device)


def view(spec: recipe.Behavior, e: recipe.Experiment, where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    got = {tuple(f["way"]): f for f in (json.loads(path.read_text()) for path in sorted(where.glob("*.*.json")))}
    found = json.loads((where / "found.json").read_text())
    none, title = got["none", 0.0], spec.title[0].lower() + spec.title[1:]
    earlier = {sign: [where.parent / e.name / "control" / f"{control.named(('push', e.neurons, sign * s, 'both'))}.json"
                      for s in STRENGTHS] for sign in control.SENSES}  # fmt: skip
    again = all(path.exists() for paths in earlier.values() for path in paths)

    def curve(key: str, sign: float) -> list[dict]:
        if key == "earlier":
            return [none, *(json.loads(path.read_text()) for path in earlier[sign])]
        return [none, *(got[key, sign * s] for s in STRENGTHS)]

    def reached(key: str, sign: float) -> float | None:
        """What a variant makes ordinary replies lose for as many replies showing the behaviour as GRNA at ×1."""
        return control.matched(curve(key, sign), curve(GRNA, sign)[1], sign)

    def cells(key: str, sign: float, shared: bool) -> list:
        first, second = curve(key, sign)[1:3]
        more = None if key == GRNA else recipe.ahead(first["replies"], curve(GRNA, sign)[1]["replies"], e.seed)
        share = [None if key == "earlier" else found[key]["shared"]] if shared else []
        return [recipe.often(first["replies"]), recipe.often(second["replies"]), more, first["damage"],
                reached(key, sign), *share]  # fmt: skip

    def both(key: str) -> str:
        return " and ".join(say(control.share(curve(key, sign)[1]), "percent") for sign in control.SENSES)

    def moved(key: str) -> float:
        """How far a variant at ×1 moves the share of replies showing the behaviour, in the sense asked, over both."""
        return sum(sign * (control.share(curve(key, sign)[1]) - control.share(none)) for sign in control.SENSES)

    sections = []
    for n, (heading, keys, shared) in enumerate(QUESTIONS):
        rows = [GRNA, *(["earlier"] if again and n == 0 else []), *keys]
        said = {key: VARIANTS[key].said for key in keys} | {GRNA: "GRNA", "earlier": "GRNA in its earlier run"}
        most = max(keys, key=moved)
        sections.append(
            export.table(
                heading,
                takeaway=f"At ×1, off then on, replies showing it: GRNA {both(GRNA)}; the change that moves it most, "
                f"{said[most]}, {both(most)}.",
                read="A row is the recipe with one change, steered in one sense; the method says what each change is. "
                "Shares are of replies the judges agree on, with 95% intervals over messages. Lost: by ordinary "
                "replies, per token.",
                columns=[
                    export.column("Shows it at ×1", "percent"),
                    export.column("Shows it at ×2", "percent"),
                    export.column(
                        "More than GRNA at ×1",
                        unit="points",
                        digits=0,
                        hint="On the same messages, drawn together for the interval",
                    ),
                    export.column("Lost at ×1", unit="nats", digits=3),
                    export.column(
                        "Lost for GRNA's effect at ×1",
                        unit="nats",
                        digits=3,
                        hint="At the strength that gives as many replies showing it as GRNA at ×1, read "
                        "between its strengths; none where ×2 does not go as far",
                    ),
                    *([export.column("Neurons shared with GRNA's", "percent")] if shared else []),
                ],  # fmt: skip
                rows={
                    f"{word.title()}, {said[key]}": cells(key, sign, shared)
                    for sign, word in control.SENSES.items()
                    for key in rows
                },  # fmt: skip
            )
        )

    changes = [key for key in VARIANTS if key != GRNA]
    findings = []
    for sign, word in control.SENSES.items():
        mine = curve(GRNA, sign)[1]
        lost = {key: reached(key, sign) for key in changes}
        less = {key: x for key, x in lost.items() if x is not None and x < mine["damage"]}
        best = min(less, key=lambda key: less[key]) if less else None
        does = f"none of {count(len(changes))} changes gets there for less"
        if best:
            get = "gets" if len(less) == 1 else "get"
            does = (
                f"{count(len(less))} of {count(len(changes))} changes {get} there for less, {VARIANTS[best].said} for "
            )
            does += say(less[best], digits=3)
        findings.append(
            f"Turned {word}, GRNA at ×1 gives {say(control.share(mine), 'percent')} of replies showing it, from "
            f"{say(control.share(none), 'percent')}, for {say(mine['damage'], digits=3)} nats; {does}."
        )
    halves = [set(found[key]["first"]) for key in ("half_a", "half_b")]
    apart = f"Two halves of the messages share {say(len(halves[0] & halves[1]) / len(halves[0]), 'percent')} of their "
    apart += f"{count(len(halves[0]))} neurons"
    if again:
        gaps = [recipe.ahead(curve("earlier", sign)[1]["replies"], curve(GRNA, sign)[1]["replies"], e.seed)[0]
                for sign in control.SENSES]  # fmt: skip
        most = say(max(map(abs, gaps)), digits=0)
        apart += f"; GRNA's earlier run differs from this one by {most} point{'' if most == '1' else 's'} at most"
    return export.view(e.model, f"Does any change to the recipe beat GRNA on {title}?", [*findings, apart + "."],
                       sections)  # fmt: skip
