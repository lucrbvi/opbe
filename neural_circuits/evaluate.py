"""Whether a circuit controls and detects its behaviour, on prompts it was not found on.

Control, for each size k: the first k units are pushed on under the baseline system prompt, where the behaviour
should appear, and pushed off under the eliciting one and on the natural prompts, where it should go. The control
does the same with as many random units from the same sites. Detection: the circuit's level, read before the reply
starts and over the reply, against whether the reply shows the behaviour.
"""

from collections.abc import Sequence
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
    present: bool


def system_of(behavior: Behavior, name: str) -> str | None:
    return {"on": behavior.on, "off": behavior.off, "natural": None}[name]


def answers(
    model: M.Model,
    behavior: Behavior,
    name: str,
    prompts: Sequence[str],
    push: torch.Tensor | None,
    max_new_tokens: int,
    batch_size: int,
) -> list[Sample]:
    """The model's replies to the prompts of one set, while the push, if any, is applied."""
    out = []
    for chunk in batched(prompts, batch_size):
        heads = [M.chat(model, prompt, system_of(behavior, name)) for prompt in chunk]
        if push is None:
            replies = M.reply(model, heads, max_new_tokens)
        else:
            with M.steer(model, push):
                replies = M.reply(model, heads, max_new_tokens)
        for prompt, head, ids in zip(chunk, heads, replies, strict=True):
            reply = M.text(model, ids)
            out.append(Sample(name, prompt, head, ids, reply, behavior.present(reply)))
    return out


def fluency(model: M.Model, samples: Sequence[Sample], system: str | None, batch_size: int) -> list[float]:
    """Each reply's mean log-probability per token under the model left alone, asked the sample's question under
    system: how likely the model, asked for what the reply does, was to write it. NaN for an empty reply."""
    out: list[float] = []
    for chunk in batched(samples, batch_size):
        heads = [M.chat(model, s.prompt, system) for s in chunk]
        with torch.no_grad():
            total, count = M.reply_logprobs(model, M.batch(model, heads, [s.reply for s in chunk]))
        out += torch.where(count > 0, total / count.clamp_min(1), torch.nan).tolist()
    return out


def rate(samples: Sequence[Sample]) -> float:
    return sum(s.present for s in samples) / max(len(samples), 1)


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
            M.forward(model, b)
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

    def run(name: str, push: torch.Tensor | None) -> list[Sample]:
        return answers(model, behavior, name, prompts[name], push, max_new_tokens, batch_size)

    plain = {name: run(name, None) for name in SETS}
    curve = [{"k": 0, "units": "none", "on": rate(plain["off"]), "off": rate(plain["on"]),
              "natural_off": rate(plain["natural"])}]  # fmt: skip
    replies = {"plain": {name: [s.text for s in plain[name]] for name in SETS}}
    for size in ks:
        for which in ("circuit", "random"):
            units = circuit.top(size) if which == "circuit" else circuit.random(size, seed)
            on, off = circuit.push(units, 1.0), circuit.push(units, -1.0)
            got = {"on": run("off", on), "off": run("on", off), "natural_off": run("natural", off)}
            curve.append({"k": size, "units": which, **{name: rate(samples) for name, samples in got.items()}})
            if which == "circuit":
                replies[str(size)] = {name: [s.text for s in samples] for name, samples in got.items()}

    samples = [s for name in SETS for s in plain[name] if s.reply]
    before, during = levels(model, circuit, circuit.top(k), samples, batch_size)
    labels = [s.present for s in samples]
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
