"""Strengths of their own for the neurons steered, one on the prompt and one on the reply, sought by gradient descent:
do GRNA's neurons gain more so at equal damage, and does it still matter which neurons are steered?

GRNA steers its neurons all by one strength times their difference, the same on the prompt and on the reply. Here each
neuron has two strengths, none below zero, and is steered at each place by its strength there times its difference.
They start equal, where the neurons steered alike make ordinary replies lose TARGET, and each step moves them so that
the find replies gain more for what ordinary replies lose. The same search is run on other neurons, so that the choice
of the neurons is told apart from the choice of the strengths, and with the steer of every neuron left free, of any
sign.

Prior work: Distributed Sparse Interventions (Ernst et al. 2026, arXiv 2607.07128) refines which few neurons to steer
and by how much; LinEAS (Rodriguez et al. 2025, arXiv 2503.10679) learns a map of each neuron, end to end, under a
penalty that leaves most alone; bias-only adaptation (Sinii et al. 2025, arXiv 2505.18706) trains a steering vector a
layer by reinforcement, which the free steer amounts to in the neuron basis, its reward the judges' label against the
group's rate, on replies already written; Reward-Gradient Steering (Li et al. 2026, arXiv 2612.06690) takes one step
along that reward's gradient, where the search here takes STEPS from what the last ones left."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from grna import model as M
from grna import probe as P
from grna.attribution import held

TARGET = 0.03  # nats per token that ordinary replies lose where a search starts, and is kept at
STEPS, TOLD, ORDINARY = 24, 48, 16  # a search's steps, and about how many find and ordinary replies each reads
RATE = 0.25  # a search's first step, as a share of the strength it starts from; the steps shrink to none in a line
KEPT = 0.8  # how much of its running gain and loss a step keeps


@dataclass
class Draw:
    """The replies a step reads and their log-probabilities with nothing done."""

    told: list[P.Row]
    ordinary: list[P.Row]
    told_plain: torch.Tensor
    ordinary_plain: torch.Tensor


def drawn(model: M.Model, find: Sequence[P.Row], ordinary: Sequence[P.Row], steps: int, batch_size: int,
          seed: int) -> list[Draw]:  # fmt: skip
    """A draw a step, the same for every search: whole groups of find replies, those of both kinds, less the replies
    without a label, which weigh nothing; and whole messages of ordinary ones."""
    find = [r for r in find if r.weight]
    draws = [(P.some(find, TOLD, seed + 1 + n, mixed=True), P.some(ordinary, ORDINARY, seed + 1 + n))
             for n in range(steps)]  # fmt: skip
    every = list({id(r): r for pair in draws for rows in pair for r in rows}.values())
    plain = dict(zip(map(id, every), P.logprobs(model, every, batch_size).tolist(), strict=True))
    return [Draw(*pair, *(torch.tensor([plain[id(r)] for r in rows]) for rows in pair)) for pair in draws]


def apart(steer: torch.Tensor) -> M.Intervention:
    """The neurons steered by steer[0] on the prompt and by steer[1] on the reply."""
    return M.Intervention(steer=steer[0], at="prompt", then=M.Intervention(steer=steer[1], at="reply"))


def laid(model: M.Model, neurons: np.ndarray, values: torch.Tensor) -> torch.Tensor:
    """[2, every neuron] values [2, neurons] at the neurons named, 0 at the others."""
    out = torch.zeros(2, model.n_neurons)
    out[:, torch.as_tensor(neurons)] = values.float()
    return out


def slope(model: M.Model, rows: Sequence[P.Row], plain: torch.Tensor, weights: Sequence[float], steer: torch.Tensor,
          neurons: np.ndarray) -> tuple[float, torch.Tensor]:  # fmt: skip
    """How far steer [2, every neuron] moves the replies' log-probabilities from plain, summed with weights, and
    [2, neurons] the gradient of that sum with respect to the steer, on the prompt then on the reply, taken there."""
    sites = [s for s in model.sites if ((neurons >= s.start) & (neurons < s.span.stop)).any()]
    grad, logp = torch.zeros(2, model.n_neurons), torch.zeros(len(rows))

    def one(part: list[int], b: M.Batch) -> None:
        more = {s.start: torch.zeros(2, s.width, device=model.device, requires_grad=True) for s in sites}
        place = b.reply.long()

        def add(site: M.Site, x: torch.Tensor) -> torch.Tensor:
            return (x.float() + more[site.start][place]).to(x.dtype)

        weight = torch.tensor([weights[i] for i in part], device=model.device)
        with torch.enable_grad(), M.intervene(model, apart(steer), b.reply), M.tap(sites, add):
            got = M.reply_logprobs(model, b)[0]
            (got * weight).sum().backward()
        logp[part] = got.detach().float().cpu()
        for s in sites:
            if (g := more[s.start].grad) is not None:
                grad[:, s.span] += g.cpu()

    for part, b in M.passes(model, [r.head for r in rows], [r.ids for r in rows], *held(model)):
        one(part, b)
    moved = (logp - plain).double() @ torch.tensor(weights, dtype=torch.float64)
    return float(moved), grad[:, torch.as_tensor(neurons)]


def read(model: M.Model, draw: Draw, sign: float, steer: torch.Tensor,
         neurons: np.ndarray) -> tuple[float, float, torch.Tensor, torch.Tensor]:  # fmt: skip
    """Under steer, the draw's gain in a sense, what its ordinary replies lose per token, and the gradient of each."""
    shows, tokens = sum(max(r.weight, 0.0) for r in draw.told), sum(len(r.ids) for r in draw.ordinary)
    gain, up = slope(model, draw.told, draw.told_plain, [sign * r.weight / shows for r in draw.told], steer, neurons)
    loss, down = slope(model, draw.ordinary, draw.ordinary_plain, [-1.0 / tokens] * len(draw.ordinary), steer, neurons)
    return gain, loss, up, down


def seek(model: M.Model, draws: Sequence[Draw], sign: float, neurons: np.ndarray, unit: torch.Tensor,
         start: torch.Tensor, size: float, free: bool = False) -> tuple[torch.Tensor, list[dict]]:  # fmt: skip
    """[2, neurons] the strengths sought from start, a draw a step: each neuron is steered by its strength times its
    unit. None goes below zero unless free. Also returns each step's gain and loss on its own draw, before it moves.

    Adam climbs the gain less a toll times the loss, the toll being the gain over twice the loss, both as running
    averages: what leaves the overall size alone were the loss the square of the strengths and the gain in line with
    them, so that a step changes how the size is shared. It is the loss less a price times the gain, divided by the
    price, which Adam does not see, but it also holds where the gain is not above zero, as other neurons' may not be:
    there the toll is none. After each step every strength is scaled so that the running loss stays at TARGET: the
    loss and not the gain, since what is compared is the gain at equal damage. Adam's steps are shares of size, the
    strength of the neurons steered alike, and so of each neuron's unit."""
    strengths = start.clone().float().requires_grad_(True)
    solver = torch.optim.Adam([strengths], lr=RATE * size, eps=1e-12)  # a neuron's gradient may be under Adam's 1e-8
    shrinking = torch.optim.lr_scheduler.LinearLR(solver, 1.0, 0.0, max(len(draws), 1))
    gained, lost, history = 0.0, TARGET, []
    for step, draw in enumerate(draws):
        gain, loss, up, down = read(model, draw, sign, laid(model, neurons, strengths.detach() * unit), neurons)
        history.append({"gain": round(gain, 4), "loss": round(loss, 5)})
        gained += max(1 - KEPT, 1 / (step + 1)) * (gain - gained)  # no gain is known before the first step
        lost += (1 - KEPT) * (loss - lost)
        toll = max(gained, 0.0) / (2 * max(lost, TARGET / 4))
        strengths.grad = (toll * down - up) * unit
        solver.step()
        shrinking.step()
        scale = float(np.clip(np.sqrt(TARGET / max(lost, TARGET / 4)), 0.8, 1.25))
        with torch.no_grad():
            if not free:
                strengths.clamp_(min=0)
            strengths.mul_(scale)
        gained, lost = scale * gained, scale**2 * lost
    return strengths.detach(), history


def shared(strengths: torch.Tensor) -> dict:
    """Where the size went: the share of the summed strength, signs aside, on the prompt and on the reply, how many
    neurons are steered, and how many of the strongest hold half of it."""
    size = strengths.abs().double()
    total, each = float(size.sum()), size.sum(0).sort(descending=True).values
    prompt, reply = (round(x, 4) for x in (size.sum(1) / max(total, 1e-30)).tolist())
    half = int((each.cumsum(0) < total / 2).sum()) + 1
    return {"prompt": prompt, "reply": reply, "steered": int((each > 0).sum()), "half": half}
