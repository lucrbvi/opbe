"""The steering vectors a behaviour's group must beat, made as the literature makes them, and whether contrasting
replies to the same message makes a better one.

Each additive vector is added to the residual stream after one layer, at every position, by a dose times itself;
its layer, in each sense, is where one dose of it moves replies most. The group-relative difference is the stream's
mean over a reply with the behaviour less without, each reply weighted against its group's rate, as the circuit's
units are. The pooled difference sets every reply with it against every reply without, whatever the message: the
usual difference of means (Rimsky et al. 2024, Im and Li 2025). The trained vector starts from the group-relative
one and keeps its norm while its direction is trained, group by group, to make the replies that show the behaviour
likelier than the others to the same message: GRPO's objective on a vector, as BiPO (Cao et al. 2024) does on pairs.
The ablation projects the group-relative direction out of the stream after every layer (Arditi et al. 2024), to turn
the behaviour off only."""

from collections.abc import Sequence

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits import probe as P
from neural_circuits.circuit import GRAD_ROWS, GRAD_TOKENS

FITTED, TUNED, EPOCHS, RATE = 600, 160, 3, 0.03  # RATE: about the angle, in radians, one Adam step turns
DOSES = {"stream": (0.5, 1.0, 2.0, 4.0, 8.0), "pooled": (0.5, 1.0, 2.0, 4.0), "trained": (0.5, 1.0, 2.0, 4.0)}
ADDED = tuple(DOSES)  # the additive vectors, stream being the group-relative difference
Placed = dict[float, tuple[int, torch.Tensor]]  # in each sense, a vector's layer and the vector


def differences(model: M.Model, rows: Sequence[P.Row], batch_size: int, after: Sequence[int],
                pooled: bool) -> torch.Tensor:  # fmt: skip
    """[layers, width] the stream's mean over replies with the behaviour less over those without, after each layer
    of after: each reply weighted against its group's rate, or with pooled every reply the judges agree on alike."""
    seen = P.resid(model, rows, batch_size, after)
    if pooled:
        shows = torch.tensor([float(r.label is True) for r in rows])
        lacks = torch.tensor([float(r.label is False) for r in rows])
    else:
        weight = torch.tensor([r.weight for r in rows])
        shows, lacks = weight.clamp_min(0), (-weight).clamp_min(0)
    return (seen * shows[:, None, None]).sum(0) / shows.sum() - (seen * lacks[:, None, None]).sum(0) / lacks.sum()


def placed(model: M.Model, tune: Sequence[P.Row], after: Sequence[int], gaps: torch.Tensor, batch_size: int) -> Placed:
    """For each sense, the layer of after where one dose of its difference moves tune's replies most, and that
    difference."""
    base = P.logprobs(model, tune, batch_size)
    out = {}
    for sign in (-1.0, 1.0):
        moved = [sign * P.contrast(P.logprobs(model, tune, batch_size, M.Way(vector=(layer, sign * gap))) - base, tune)
                 for layer, gap in zip(after, gaps, strict=True)]  # fmt: skip
        out[sign] = (after[int(np.argmax(moved))], gaps[int(np.argmax(moved))])
    return out


def trained(model: M.Model, rows: Sequence[P.Row], layer: int, start: torch.Tensor, sign: float,
            seed: int) -> torch.Tensor:  # fmt: skip
    """start's direction trained, at start's norm, so that added in sign's sense it makes the replies that show the
    behaviour likelier than the others to the same message, or less likely when sign is negative: Adam on one group
    of rows a step, for EPOCHS passes over the groups."""
    norm = float(start.norm())
    direction = (start / norm).to(model.device, torch.float32).clone().requires_grad_(True)
    solver = torch.optim.Adam([direction], lr=RATE / direction.numel() ** 0.5)
    groups: dict[int, list[P.Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    mine = [g for g in groups.values() if any(r.weight > 0 for r in g)]
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for i in rng.permutation(len(mine)):
            group = mine[i]
            shows = sum(r.weight for r in group if r.weight > 0)
            solver.zero_grad()
            for part, b in M.passes(model, [r.head for r in group], [r.ids for r in group], GRAD_ROWS, GRAD_TOKENS):
                weight = torch.tensor([group[j].weight for j in part], device=model.device)
                way = M.Way(vector=(layer, sign * norm * direction / direction.norm()))
                with torch.enable_grad(), M.acting(model, way):
                    (-sign * (M.reply_logprobs(model, b)[0].float() * weight).sum() / shows).backward()
            solver.step()
    return (norm * direction / direction.norm()).detach().cpu()


def made(model: M.Model, known: P.Known, kinds: set[str], batch_size: int, seed: int) -> tuple[dict, dict]:
    """The vectors of the kinds asked, and what to note of each: {kind: {sense: (layer, vector)}} for the additive
    ones, {"ablate": direction} for the ablation, the group-relative difference turned off."""
    find, after = known.rows["find"], tuple(range(2, model.n_layers, 4))
    tune = P.some(find, TUNED, seed + 1, mixed=True)
    out: dict = {}
    info: dict = {}
    if kinds & {"stream", "trained", "ablate"}:
        fit = P.some(find, FITTED, seed, mixed=True)
        out["stream"] = placed(model, tune, after, differences(model, fit, batch_size, after, False), batch_size)
    if "pooled" in kinds:
        fit = [r for r in P.some(find, FITTED, seed) if r.label is not None]
        out["pooled"] = placed(model, tune, after, differences(model, fit, batch_size, after, True), batch_size)
    if "trained" in kinds:
        fit = P.some(find, FITTED, seed, mixed=True)
        held = P.some(known.rows["held"], TUNED, seed, mixed=True)
        base = P.logprobs(model, held, batch_size)
        out["trained"] = {}
        for sign, (layer, start) in out["stream"].items():
            got = trained(model, fit, layer, start, sign, seed)
            moved = [sign * P.contrast(P.logprobs(model, held, batch_size, M.Way(vector=(layer, sign * v))) - base,
                                       held) for v in (start, got)]  # fmt: skip
            out["trained"][sign] = (layer, got)
            info[sign] = {"cosine": round(float(torch.cosine_similarity(start, got, 0)), 4),
                          "held_contrast": [round(x, 4) for x in moved]}  # fmt: skip
    if "ablate" in kinds:
        gap = out["stream"][-1.0][1]
        out["ablate"] = gap / gap.norm()
    return out, info
