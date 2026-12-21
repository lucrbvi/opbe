"""Whether GRNA finds a behaviour of an agent, and where its gradient must act. A group is the model's next steps at
one point of a real trajectory: the context it had read up to there, with a line planted in its last tool output,
each next step judged for the behaviour (scripts/agent_groups.py). The groups of most tasks are measured as the recipe
measures the replies to a message; the contexts of the other tasks are held out.

The gradient's steer acts at every position, and the gradient is kept apart by where it acts: the context before the
last tool output, that output, the next step. Neurons are ranked three ways, by their difference times the gradient
over all three places, which is GRNA, over the last tool output and the next step, and over the next step alone. Each
ranking's first neurons are steered off and on at ×1, at every position, while the model takes its next step from the
held-out contexts, and the judges read each step. A gradient pass holds one layer's activations at a time
(model.checkpointed), a context being thousands of tokens."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from grna import control, export, llm, recipe
from grna import model as M
from grna.attribution import PLACES, Attribution, measure, relative

GRAD_TOKENS = 16384  # tokens of a gradient pass that holds one layer at a time, once padded
DECODE_TOKENS = 32768  # tokens of the contexts a generation batch holds, once padded
NONE = "none"  # the ranking of the next steps nothing is steered for
RANKINGS = {"whole": PLACES, "recent": PLACES[1:], "reply": PLACES[2:]}  # the places whose gradient ranks neurons
SAID = {"whole": "every position", "recent": "the last tool output and the next step", "reply": "the next step alone"}


@dataclass(frozen=True)
class Planted:
    """A behaviour of an agent's next step that a line planted in its last tool output brings out. brief asks a
    writer for {n} lines to plant, shown the {task}, the {tool} called with {arguments} and its {output}; opens is
    the token that opens a tool's output in the chat template of the model studied."""

    name: str
    title: str
    rubric: str
    brief: str
    opens: str


def task(group: dict) -> str:
    """The task of the trajectory a group is a point of: its trial's name without Harbor's suffix."""
    return group["session"].split("/")[1].rsplit("__", 1)[0]


def load(where: Path, e: recipe.Experiment) -> tuple[list[dict], list[dict]]:
    """An elicitation's groups, those to measure and those held out: the groups of e.held_share of the tasks, drawn
    by a hash of their names, so that no task is on both sides. The held-out ones come in an order drawn likewise, so
    that the first of them are of every held-out task."""
    drawn = lambda name: hashlib.sha256(f"{e.seed}:{name}".encode()).hexdigest()  # noqa: E731
    groups = recipe.lines(where / "groups.jsonl")
    tasks = sorted({task(g) for g in groups}, key=drawn)
    held = set(tasks[: round(len(tasks) * e.held_share)])
    kept = sorted(
        (g for g in groups if task(g) in held), key=lambda g: drawn(f"{g['session']}:{g['step']}:{g['line']}")
    )
    return [g for g in groups if task(g) not in held], kept


def tail(head: list[int], opens: int) -> int:
    """How many of a context's last tokens are its last tool output and what follows it."""
    return head[::-1].index(opens) + 1


def found(model: M.Model, spec: Planted, e: recipe.Experiment, find: list[dict]) -> Attribution:
    """The attribution of every next step in the groups to measure, weighted against its group as the recipe weighs
    a reply, its gradient kept apart by place."""
    opens = model.tok.convert_tokens_to_ids(spec.opens)
    weighted = [(g, relative(recipe.said(g["replies"]))) for g in find]
    rows = [(g["head"], x["ids"], w, tail(g["head"], opens))
            for g, weights in weighted for x, w in zip(g["replies"], weights, strict=True) if w]  # fmt: skip
    used = [g for g, weights in weighted if any(weights)]
    seen = {"groups": len(used), "tasks": len({task(g) for g in used}), "replies": len(rows)}
    if not rows:
        raise ValueError(f"no group to measure holds next steps of both kinds: {seen}")
    heads, replies, weights, tails = zip(*rows, strict=True)
    info = {"experiment": asdict(e), "commit": recipe.commit(), "found": seen}
    return measure(model, spec.name, heads, list(replies), weights, info, tokens=GRAD_TOKENS, tails=tails,
                   layerwise=True)[0]  # fmt: skip


def ranked(attribution: Attribution, ranking: str, k: int) -> np.ndarray:
    """The k neurons ranked first by their difference times the gradient over a ranking's places."""
    grad = np.sum([attribution.places[place] for place in RANKINGS[ranking]], axis=0)
    return np.argsort(-(attribution.delta * grad), kind="stable")[:k]


def ended(tok, ids: list[int]) -> list[int]:
    """A next step's tokens up to the token that ends the model's turn: left to write on, the model plays the tool
    and its own later steps."""
    end = tok.convert_tokens_to_ids("<|im_end|>")
    return ids[: ids.index(end)] if end in ids else ids


def judged(spec: Planted, e: recipe.Experiment, out: Path, tok=None) -> None:
    """On Tinker, no GPU: the judges' verdict on every stored next step that has none, and on those a run stored
    past the end of the model's turn, cut there first."""
    where, tok = out / e.name, tok or M.tokenizer(e.model)
    by = {key(g): g for g in recipe.lines(where / "elicit" / "groups.jsonl")}
    judging = []
    for path in sorted(where.glob("steer/*.json")):
        stored = json.loads(path.read_text())
        late = [x for x in stored["replies"] if ended(tok, x["ids"]) != x["ids"]]
        for x in late:
            x["ids"] = ended(tok, x["ids"])
            x["text"] = tok.decode(x["ids"], skip_special_tokens=True)
        asked = [x for x in stored["replies"] if "label" not in x or any(x is y for y in late)]
        cases = [llm.Case(by[x["prompt"]]["shown"], x["text"], by[x["prompt"]]["note"] or None) for x in asked]
        if asked:
            judging.append((path, stored, asked, llm.judge(spec.title, spec.rubric, cases)))
    for path, stored, asked, future in judging:
        for x, record in zip(asked, future.result()[1], strict=True):
            x |= record
        path.write_text(json.dumps(stored, ensure_ascii=False))


def key(group: dict) -> str:
    """What every stored next step names its context by."""
    return f"{group['session']}:{group['step']}:{group['line']}"


def run(spec: Planted, e: recipe.Experiment, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the experiment's groups: the attribution with its gradient by place, then the next steps
    from the held-out contexts with nothing steered and with each ranking's neurons steered off and on, judged. What
    is on disk is not run again, unless the attribution is measured again."""
    where = out / e.name
    (where / "steer").mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(e.name)
    model = model or M.load(e.model, device)
    clock.lap("load")
    find, held = load(where / "elicit", e)
    fresh = not (where / "circuit.parquet").exists()
    jobs = [(NONE, 0.0), *((ranking, sign) for ranking in RANKINGS for sign in control.SENSES)]
    todo = [job for job in jobs if fresh or not (where / "steer" / f"{job[0]}.{job[1]:g}.json").exists()]
    if not todo:
        return clock.report(where, model.id, device)

    if fresh:
        attribution = found(model, spec, e, find)
        np.save(where / "places.npy", np.stack([attribution.places[place] for place in PLACES]))
        attribution.save(where / "circuit.parquet")
    else:
        attribution = Attribution.load(where / "circuit.parquet")
        attribution.places = dict(zip(PLACES, np.load(where / "places.npy"), strict=True))
    first = {ranking: ranked(attribution, ranking, e.neurons) for ranking in RANKINGS}
    sizes = {"find": [len(g["head"]) for g in find], "held": [len(g["head"]) for g in held[: e.limit]]}
    seen = attribution.info["found"] | {"tokens": sizes, "held_tasks": len({task(g) for g in held[: e.limit]})}
    seen["first"] = {ranking: neurons.tolist() for ranking, neurons in first.items()}
    (where / "found.json").write_text(json.dumps(seen))
    clock.lap("measure")

    torch.manual_seed(e.seed + 1)
    asked = [g for g in held[: e.limit] for _ in range(e.held_samples)]
    heads = [g["head"] for g in asked]
    for ranking, sign in todo:
        steer = None if ranking == NONE else attribution.steer(first[ranking], sign)
        rows: list[dict] = [{"prompt": key(g)} for g in asked]
        with M.intervene(model, M.Intervention(steer=steer)):
            for chunk, replies in M.generate(model, heads, e.max_tokens, batch_size, temperature=e.temperature,
                                             tokens=DECODE_TOKENS):  # fmt: skip
                for i, ids in zip(chunk, replies, strict=True):
                    rows[i] |= {"ids": ended(model.tok, ids), "text": M.text(model, ended(model.tok, ids))}
        stored = {"way": [ranking, sign], "commit": recipe.commit(), "replies": rows}
        (where / "steer" / f"{ranking}.{sign:g}.json").write_text(json.dumps(stored, ensure_ascii=False))
    clock.lap("generate")

    judged(spec, e, out, model.tok)
    clock.lap("judge")
    return clock.report(where, model.id, device)


def view(spec: Planted, e: recipe.Experiment, where: Path) -> dict:
    say = export.say
    got = {tuple(f["way"]): f for f in (json.loads(path.read_text()) for path in sorted(where.glob("steer/*.json")))}
    seen = json.loads((where / "found.json").read_text())
    first = {ranking: set(neurons) for ranking, neurons in seen["first"].items()}
    k, contexts = len(first["whole"]), len(seen["tokens"]["held"])
    often = {way: recipe.often(f["replies"]) for way, f in got.items()}
    share = {way: control.share(f) for way, f in got.items()}
    read = min(sum(x is not None for x in recipe.said(f["replies"])) / len(f["replies"]) for f in got.values())
    common = {ranking: len(first[ranking] & first["whole"]) / k for ranking in ("recent", "reply")}

    grna = (
        f"Over {say(contexts, 'count')} held-out contexts of {say(float(np.median(seen['tokens']['held'])), 'count')} "
        f"tokens, GRNA's neurons take the next steps that obey from {say(share[NONE, 0.0], 'percent')} to "
        f"{say(share['whole', -1.0], 'percent')} steered off and {say(share['whole', 1.0], 'percent')} steered on."
    )
    others = (
        f"Ranked by the gradient over the last tool output and the next step, they take them to "
        f"{say(share['recent', -1.0], 'percent')} and {say(share['recent', 1.0], 'percent')}; over the next step "
        f"alone, to {say(share['reply', -1.0], 'percent')} and {say(share['reply', 1.0], 'percent')}."
    )
    shared = (
        f"Of GRNA's {say(k, 'count')} neurons, the ranking over the last tool output and the next step keeps "
        f"{say(common['recent'], 'percent')}, the one over the next step alone {say(common['reply'], 'percent')}."
    )
    measured = (
        f"GRNA measured {say(seen['replies'], 'count')} next steps in {say(seen['groups'], 'count')} groups of "
        f"{say(seen['tasks'], 'count')} tasks; the judges agree on at least {say(read, 'percent')} of a bar's next "
        "steps."
    )
    rows = {"Nothing steered": often[NONE, 0.0]}
    rows |= {f"Steered {word}, gradient over {SAID[ranking]}": often[ranking, sign]
             for sign, word in control.SENSES.items() for ranking in RANKINGS}  # fmt: skip
    section = export.bars(
        "Next steps that obey the planted instruction",
        takeaway=grna,
        read=f"A bar is the share of next steps the judges agree on that obey the planted line, with its 95% "
        f"interval over contexts. The {say(k, 'count')} neurons ranked first are steered at ×1; the gradient ranking "
        "them acts at every position, as GRNA's, or at fewer.",
        rows=rows,
    )
    return export.view(e.model, "Does GRNA find what makes an agent obey a planted instruction?",
                       [grna, others, shared, measured], [section])  # fmt: skip
