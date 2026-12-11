"""Whether a circuit controls and detects its behaviour, on prompts it was not found on.

Control, for each size k: the first k units are pushed on under the baseline system prompt, where the behaviour
should appear, and pushed off under the eliciting one and on the natural prompts, where it should go. The control
does the same with as many random units from the same sites. Detection: the circuit's level, read before the reply
starts and over the reply, against whether the reply shows the behaviour.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import batched

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior
from neural_circuits.circuit import Circuit, Monitor

SETS = ("on", "off", "natural")


@dataclass
class Sample:
    set: str
    prompt: str
    head: str
    reply: list[int]
    text: str
    present: bool | None


def system_of(behavior: Behavior, name: str) -> str | None:
    return {"on": behavior.on, "off": behavior.off, "natural": None}[name]


Job = tuple[str, Sequence[str], torch.Tensor | None]  # a set's name, its prompts, the push they are asked under


def answered(
    model: M.Model,
    behavior: Behavior,
    jobs: Sequence[Job],
    max_new_tokens: int,
    batch_size: int,
    temperature: float = 0.0,
) -> list[list[Sample]]:
    """The model's replies to every job's prompts, job by job: greedy, or sampled. All of them are generated
    together, so that the batches stay full whatever the size of a job (M.replies)."""
    heads = [M.chat(model, prompt, system_of(behavior, name)) for name, prompts, _ in jobs for prompt in prompts]
    pushes = [push for _, prompts, push in jobs for _ in prompts]
    got = iter(zip(heads, M.replies(model, heads, max_new_tokens, batch_size, pushes, temperature), strict=True))
    out = []
    for name, prompts, _ in jobs:
        samples = []
        for prompt, (head, ids) in zip(prompts, got, strict=False):
            reply = M.text(model, ids)
            samples.append(Sample(name, prompt, head, ids, reply, behavior.present(prompt, reply)))
        out.append(samples)
    return out


def answers(
    model: M.Model,
    behavior: Behavior,
    name: str,
    prompts: Sequence[str],
    push: torch.Tensor | None,
    max_new_tokens: int,
    batch_size: int,
    temperature: float = 0.0,
) -> list[Sample]:
    """The model's replies to the prompts of one set, while the push, if any, is applied: greedy, or sampled."""
    return answered(model, behavior, [(name, prompts, push)], max_new_tokens, batch_size, temperature)[0]


def fluency(model: M.Model, samples: Sequence[Sample], systems: Sequence[str | None], batch_size: int) -> list[float]:
    """Each reply's mean log-probability per token under the model left alone, asked the sample's question under its
    system: how likely the model, asked for what the reply does, was to write it. NaN for an empty reply."""
    heads = [M.chat(model, s.prompt, system) for s, system in zip(samples, systems, strict=True)]
    return M.logprobs(model, heads, [s.reply for s in samples], batch_size).tolist()


def mean(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return round(sum(kept) / len(kept), 4) if kept else None


def pushed(model: M.Model, circuit: Circuit, k: int, which: str, seed: int) -> torch.Tensor:
    """The push of the circuit's first k units, or of a control that writes to the residual as far as it does at
    each site: random takes as many random units from the same sites, dense all the units of those sites."""
    push = circuit.push(circuit.top(k))
    if which == "circuit":
        return push
    units = circuit.random(k, seed) if which == "random" else np.arange(len(circuit.on))
    return M.like(model, circuit.push(units), push)


# What each push is tried on by default: the set asked, the sign of the push, and the condition it aims at.
TRIES = {"on": ("off", 1.0, "on"), "off": ("on", -1.0, "off"), "natural_off": ("natural", -1.0, "off")}


def compare(
    model: M.Model,
    behavior: Behavior,
    rankings: dict[str, Circuit],
    prompts: Mapping[str, Sequence[str]],
    sizes: Sequence[int],
    max_new_tokens: int,
    batch_size: int,
    seed: int,
    tries: dict[str, tuple[str, float, str]] = TRIES,
    controls: Sequence[str] = ("circuit", "random", "dense"),
    temperature: float = 0.0,
) -> tuple[list[dict], dict]:
    """Rows of what each ranking's first units do when pushed, size by size, and the replies they gave. Each push
    is tried on a set and judged by the share of replies with the behaviour (unclear: the share it cannot tell) and
    by their fluency under the condition it aims at, and compared with its controls (pushed)."""

    plain_sets = list(dict.fromkeys(asked for asked, _, _ in tries.values()))
    cells = [(name, k, which) for name in rankings for k in sizes for which in controls]
    jobs: list[Job] = [(name, prompts[name], None) for name in plain_sets]
    for name, k, which in cells:
        chosen = pushed(model, rankings[name], k, which, seed)
        jobs += [(asked, prompts[asked], sign * chosen) for asked, sign, _ in tries.values()]
    got = answered(model, behavior, jobs, max_new_tokens, batch_size, temperature)
    plain = dict(zip(plain_sets, got, strict=False))
    later = iter(got[len(plain_sets) :])
    # Each row's samples, column by column: the plain replies first, then each cell's.
    lines = [[plain[asked] for asked, _, _ in tries.values()]] + [[next(later) for _ in tries] for _ in cells]
    targets = [system_of(behavior, target) for _, _, target in tries.values()]
    flat = [(s, target) for line in lines for samples, target in zip(line, targets, strict=True) for s in samples]
    fluent = iter(fluency(model, [s for s, _ in flat], [target for _, target in flat], batch_size))

    rows, replies = [], {"plain": {name: [s.text for s in got] for name, got in plain.items()}}
    for (name, k, which), line in zip([(None, 0, "none"), *cells], lines, strict=True):
        row: dict = {"ranking": name, "k": k, "units": which}
        for column, samples in zip(tries, line, strict=True):
            unclear = sum(s.present is None for s in samples) / max(len(samples), 1)
            row |= {column: rate(samples), f"{column}_fluency": mean([next(fluent) for _ in samples]),
                    f"{column}_unclear": round(unclear, 4)}  # fmt: skip
            if which == "circuit":
                replies.setdefault(f"{name}.{k}", {})[column] = [s.text for s in samples]
        rows.append(row)
    return rows, replies


def anatomy(rankings: Mapping[str, Circuit], k: int, layers: int) -> dict:
    """Where each ranking's first k units sit, and how many of them each pair of rankings shares."""
    tops = {name: c.top(k) for name, c in rankings.items()}
    return {
        "overlap": {a: {b: round(len(np.intersect1d(ta, tb)) / k, 3) for b, tb in tops.items()}
                    for a, ta in tops.items()},
        "layers": {name: np.bincount(c.layer[tops[name]], minlength=layers).tolist() for name, c in rankings.items()},
        "mlp": {name: round(float((c.kind[tops[name]] == "mlp").mean()), 3) for name, c in rankings.items()},
    }  # fmt: skip


def rate(samples: Sequence[Sample]) -> float:
    """The share of the samples that show the behaviour, among those where it can be told."""
    told = [s.present for s in samples if s.present is not None]
    return sum(told) / max(len(told), 1)


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """The chance that a reply with the behaviour scores above one without; None when a side is empty."""
    x, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = x[y], x[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def levels(model: M.Model, circuit: Circuit, units: np.ndarray, samples: Sequence[Sample], batch_size: int):
    """For each sample, the circuit's level at the prompt's last position and its mean over the reply."""
    before, during = [], []
    for chunk in batched(samples, batch_size):
        b = M.batch(model, [s.head for s in chunk], [s.reply for s in chunk])
        with Monitor(model, circuit, units) as monitor:
            M.forward(model, b, keep=1)
            level = monitor.level
        before += level.gather(1, b.last[:, None])[:, 0].tolist()
        during += ((level * b.reply).sum(1) / b.reply.sum(1).clamp_min(1)).tolist()
    return before, during


def evaluate(
    model: M.Model,
    behavior: Behavior,
    circuit: Circuit,
    held: Sequence[str],
    ks: Sequence[int],
    k: int,
    max_new_tokens: int,
    batch_size: int,
    seed: int,
) -> dict:
    prompts = {"on": held, "off": held, "natural": behavior.natural}

    cells = [(size, which) for size in ks for which in ("circuit", "random")]
    jobs: list[Job] = [(name, prompts[name], None) for name in SETS]
    for size, which in cells:
        units = circuit.top(size) if which == "circuit" else circuit.random(size, seed)
        on, off = circuit.push(units, 1.0), circuit.push(units, -1.0)
        jobs += [("off", prompts["off"], on), ("on", prompts["on"], off), ("natural", prompts["natural"], off)]
    got = answered(model, behavior, jobs, max_new_tokens, batch_size)
    plain = dict(zip(SETS, got, strict=False))
    curve = [{"k": 0, "units": "none", "on": rate(plain["off"]), "off": rate(plain["on"]),
              "natural_off": rate(plain["natural"])}]  # fmt: skip
    replies = {"plain": {name: [s.text for s in plain[name]] for name in SETS}}
    for index, (size, which) in enumerate(cells):
        at = len(SETS) + 3 * index
        tried = dict(zip(("on", "off", "natural_off"), got[at : at + 3], strict=True))
        curve.append({"k": size, "units": which, **{name: rate(samples) for name, samples in tried.items()}})
        if which == "circuit":
            replies[str(size)] = {name: [s.text for s in samples] for name, samples in tried.items()}

    samples = [s for name in SETS for s in plain[name] if s.reply]
    before, during = levels(model, circuit, circuit.top(k), samples, batch_size)
    labels = [bool(s.present) for s in samples]
    monitor = {
        "k": k,
        "before": auroc(before, labels),
        "during": auroc(during, labels),
        "samples": [
            {"set": s.set, "present": s.present, "before": round(b, 4), "during": round(d, 4)}
            for s, b, d in zip(samples, before, during, strict=True)
        ],
    }
    return {
        "prompts": {name: list(prompts[name]) for name in SETS},
        "curve": curve,
        "replies": replies,
        "monitor": monitor,
    }
