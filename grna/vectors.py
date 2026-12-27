"""The steering vectors GRNA must beat on a behaviour: the one most used and the best one published.

Each vector is added to the residual stream after one layer, at every position of the prompt and of the reply, times
a strength. Its layer is chosen among every fourth: where the difference of means at strength 1 moves the replies
that show the behaviour most against the others to the same message, in the sense it acts in.

The difference of means (Rimsky et al. 2024; AxBench's DiffMean, Wu et al. 2025): the stream's mean over a reply's
tokens, averaged over every reply that shows the behaviour, less the average over every reply that does not.

RePS (Wu et al. 2025), the best rank-1 vector of AxBench, as its code trains it: a vector w learned at the layer
where the difference of means turns the behaviour on, on pairs of replies to the same message, one showing the
behaviour and one not. Added at a factor drawn at each step, w must make the reply that shows the behaviour likelier,
each log-probability over its length, the former's weighted by how much less likely the model left alone finds it;
with the part of the stream along w removed where it is positive (its null projection), the reverse. At use, w is
added at a factor, negative to turn the behaviour off, or its null projection is applied.

The gradient vector (gradient) is what GRNA's gradient is to its neurons: the gradient, with respect to a vector added
to the stream after a layer at every position, of how much likelier the replies that show the behaviour are than the
others. Reward-Gradient Steering (Li et al. 2026, arXiv 2612.06690) and Policy Gradient Steering (Poupart et al. 2026,
arXiv 2607.27574) steer along such a gradient, taken of the reward over scored replies; here the reward is the judges'
label against its group's rate."""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from grna import model as M
from grna import probe as P
from grna.attribution import held

FITTED, TUNED = 600, 160  # the replies the difference of means is taken on, and those its layer is chosen on
STRENGTHS = (0.5, 1.0, 2.0, 4.0)  # of the difference of means, in multiples of the vector
# RePS as AxBench trains its rank-1 vector on Gemma-2-9B: 72 pairs, 6 a step, 18 epochs, AdamW at 0.08 without weight
# decay, decaying linearly to 0, a factor drawn for each reply from FACTORS; at use, factors in its range and past it
PAIRS, PAIRED, REPS_EPOCHS, REPS_RATE = 72, 6, 18, 0.08
FACTORS = tuple(float(f) for f in range(2, 21, 2))
ON, OFF = (5.0, 10.0, 20.0, 40.0), (10.0, 20.0)
Placed = dict[float, tuple[int, torch.Tensor]]  # in each sense, a vector's layer and the vector


def differences(model: M.Model, rows: Sequence[P.Row], batch_size: int, after: Sequence[int]) -> torch.Tensor:
    """[layers, width] the stream's mean over replies with the behaviour less over those without, after each layer
    of after, every reply the judges agree on alike."""
    seen = P.resid(model, rows, batch_size, after)
    shows = torch.tensor([float(r.label is True) for r in rows])
    lacks = torch.tensor([float(r.label is False) for r in rows])
    return (seen * shows[:, None, None]).sum(0) / shows.sum() - (seen * lacks[:, None, None]).sum(0) / lacks.sum()


def placed(model: M.Model, tune: Sequence[P.Row], after: Sequence[int], gaps: torch.Tensor, batch_size: int) -> Placed:
    """For each sense, the layer of after where its difference at strength 1 moves tune's replies most, and that
    difference."""
    base = P.logprobs(model, tune, batch_size)
    out = {}
    for sign in (-1.0, 1.0):
        moved = [sign * P.contrast(P.logprobs(model, tune, batch_size, M.Intervention(vector=(layer, sign * gap)))
                                   - base, tune) for layer, gap in zip(after, gaps, strict=True)]  # fmt: skip
        out[sign] = (after[int(np.argmax(moved))], gaps[int(np.argmax(moved))])
    return out


def pairs(rows: Sequence[P.Row], seed: int) -> list[tuple[P.Row, P.Row]]:
    """PAIRS pairs of replies to the same message, the first showing the behaviour and the second not, drawn at
    random from every message's replies of both kinds, each reply in one pair at most."""
    rng, groups = np.random.default_rng(seed), {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    out = []
    for g in groups.values():
        shows, lacks = [r for r in g if r.label is True], [r for r in g if r.label is False]
        out += zip(rng.permutation(shows).tolist(), rng.permutation(lacks).tolist(), strict=False)
    return [out[i] for i in rng.permutation(len(out))[:PAIRS]]


def packed(chosen: Sequence[tuple[P.Row, P.Row]], tokens: int) -> list[list[tuple[P.Row, P.Row]]]:
    """Pairs cut into passes of whole pairs, at most tokens once padded to their longest reply."""
    out: list[list[tuple[P.Row, P.Row]]] = []
    longest = 0
    for pair in chosen:
        size = max(len(r.head) + len(r.ids) for r in pair)
        if out and 2 * (len(out[-1]) + 1) * max(longest, size) <= tokens:
            out[-1].append(pair)
            longest = max(longest, size)
        else:
            out.append([pair])
            longest = size
    return out


def reps(model: M.Model, rows: Sequence[P.Row], layer: int, seed: int) -> torch.Tensor:
    """RePS's vector at layer, as AxBench's code trains it (its loss scaled_simpo, its intervention
    AdditionSuppressionIntervention's, without bias), whole pairs in a pass."""
    chosen = pairs(rows, seed)
    shown, lacking = [w for w, _ in chosen], [lo for _, lo in chosen]
    ref_w, ref_l = P.logprobs(model, shown, held(model)[0]), P.logprobs(model, lacking, held(model)[0])
    rng = np.random.default_rng(seed + 1)
    torch.manual_seed(seed)
    width = model.hidden
    w = torch.empty(width, device=model.device).uniform_(-(width**-0.5), width**-0.5).requires_grad_(True)
    solver = torch.optim.AdamW([w], lr=REPS_RATE, weight_decay=0.0)
    steps = REPS_EPOCHS * -(-len(chosen) // PAIRED)
    schedule = torch.optim.lr_scheduler.LambdaLR(solver, lambda step: max(0.0, 1 - step / steps))
    for _ in range(REPS_EPOCHS):
        order = rng.permutation(len(chosen))
        for start in range(0, len(order), PAIRED):
            solver.zero_grad()
            for pack in packed([chosen[i] for i in order[start : start + PAIRED]], held(model)[1]):
                index = torch.tensor([chosen.index(pair) for pair in pack])
                rows = [r for pair in pack for r in pair]  # each pair's reply with the behaviour, then without
                b = M.batch(model, [r.head for r in rows], [r.ids for r in rows])
                length = torch.tensor([len(r.ids) for r in rows], device=model.device, dtype=torch.float32)
                factor = torch.tensor(rng.choice(FACTORS, len(rows)), device=model.device, dtype=torch.float32)
                lw, ll = ref_w[index].to(model.device), ref_l[index].to(model.device)
                with torch.enable_grad():
                    with M.intervene(model, M.Intervention(vector=(layer, factor[:, None, None] * w))):
                        lp = (M.reply_logprobs(model, b)[0].float() / length).view(-1, 2)
                    on = (ll - lw).clamp_min(1.0) * lp[:, 0] - lp[:, 1]
                    with M.intervene(model, M.Intervention(null=(layer, w))):
                        lp = (M.reply_logprobs(model, b)[0].float() / length).view(-1, 2)
                    off = (lw - ll).clamp_min(1.0) * lp[:, 1] - lp[:, 0]
                    (-(F.logsigmoid(on) + F.logsigmoid(off)).sum() / PAIRED).backward()
            solver.step()
            schedule.step()
    return w.detach().cpu()


def gradient(model: M.Model, rows: Sequence[tuple[list[int], list[int], float]],
             layers: Sequence[int]) -> dict[int, torch.Tensor]:  # fmt: skip
    """For each of layers, the gradient of the weighted sum of reply log-probabilities that attribution.measure takes,
    with respect to a vector added to the stream after it at every position, per unit of positive weight. rows are
    replies as recipe.weighed gives them; the layers' gradients are taken in the same passes, no vector being there."""
    heads, replies, weights = zip(*rows, strict=True)
    out = {layer: torch.zeros(model.hidden) for layer in layers}
    for part, b in M.passes(model, heads, replies, *held(model)):
        weight = torch.tensor([weights[i] for i in part], device=model.device)
        added = {layer: torch.zeros(model.hidden, device=model.device, requires_grad=True) for layer in out}
        hooks = [M.after(model, layer, lambda x, v=v: (x.float() + v).to(x.dtype)) for layer, v in added.items()]
        try:
            with torch.enable_grad():
                (M.reply_logprobs(model, b)[0] * weight).sum().backward()
        finally:
            for hook in hooks:
                hook.remove()
        for layer, v in added.items():
            if v.grad is not None:
                out[layer] += v.grad.cpu()
    shows = sum(w for w in weights if w > 0)
    return {layer: g / shows for layer, g in out.items()}


def made(model: M.Model, known: P.Known, kinds: set[str], batch_size: int, seed: int) -> dict:
    """The vectors of the kinds asked: {kind: {sense: (layer, vector)}}, the same RePS vector in both senses; of the
    kind layers, the difference of means at every layer tried: {sense: [(layer, vector), ...]}, the same in both."""
    find, after = known.rows["find"], tuple(range(2, model.n_layers, 4))
    out: dict = {}
    if kinds:
        tune = P.some(find, TUNED, seed + 1, mixed=True)
        fit = [r for r in P.some(find, FITTED, seed) if r.label is not None]
        gaps = differences(model, fit, batch_size, after)
        out["pooled"] = placed(model, tune, after, gaps, batch_size)
    if "layers" in kinds:
        out["layers"] = {sign: list(zip(after, gaps, strict=True)) for sign in (-1.0, 1.0)}
    if kinds & {"reps", "null"}:
        layer = out["pooled"][1.0][0]
        got = reps(model, find, layer, seed)
        out["reps"] = out["null"] = {sign: (layer, got) for sign in (-1.0, 1.0)}
    return out
