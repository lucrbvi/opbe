"""How much of a behaviour a set of units carries, tested by patching: a unit takes the value it has, at the same
position, in the paired run under the other condition.

A behaviour is given by pairs: one user prompt under the behaviour's system prompt (on) and under the baseline's (off),
whose tokens line up one for one, with both conditions' replies forced after each. The margin of a pair is how much
likelier its on reply is than its off reply, in summed log-probability. A test patches some units and reads the margin
on held pairs, as a share of the way from the margin under off (0) to the margin under on (1):

    sufficiency  under on, every unit outside the circuit takes its value under off: 1 if the circuit carries it all
    necessity    under on, the circuit's units take their values under off: 0 if nothing else carries it
    inject       under off, the circuit's units take their values under on: 1 if they bring it on their own
    rest         under off, every other unit takes its value under on: 0 if the rest cannot bring it

Sufficiency is the faithfulness of Hanna et al. 2024 and necessity the completeness of Marks et al. 2024. A circuit's
error is read two ways: from sufficiency and necessity (error), or from the two tests on its own units, necessity and
inject (mediation), which ask whether the behaviour passes through the units rather than whether they compute it from
the prompt alone. A ranking's error is a circuit's averaged over its first k units for k evenly spread in log scale
(error_area), as MIB's CMD does (Mueller et al. 2025). Patching
every unit gives the off run exactly, since the units are all that the layers add to the residual (closure). A unit can
also take a constant instead (zero, or a mean), for comparison.

Units are scored by integrated gradients over the input (Hanna et al. 2024): the margin's gradient with respect to each
unit at each position, averaged along the path that blends the off prompt's embeddings into the on prompt's, times the
unit's difference between the two runs at that position, summed over positions (attribute).

A unit can also be taken at two places apart, over the prompt and over the reply (Haklay et al. 2025): a place's index
is the unit's plus the number of units for the reply, and a circuit of places is patched where its places are.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior

# Each test: the condition the input is under, the condition the patched values come from, and whether the circuit's
# units are patched (True) or every other unit (False). What a source other than on and off means is in patched().
TESTS = {
    "sufficiency": ("on", "off", False),
    "necessity": ("on", "off", True),
    "inject": ("off", "on", True),
    "rest": ("off", "on", False),
}
GOAL = {"sufficiency": 1.0, "necessity": 0.0, "inject": 1.0, "rest": 0.0}


@dataclass
class Pairs:
    """Prompts under on and off, lined up token for token, and each prompt's reply under each condition."""

    heads: dict[str, list[str]]
    replies: dict[str, list[list[int]]]

    def __len__(self) -> int:
        return len(self.heads["on"])


def pairs(model: M.Model, behavior: Behavior, prompts: Sequence[str], max_new_tokens: int, batch_size: int) -> Pairs:
    """The prompts under the behaviour's system prompt and the baseline's, with the greedy reply to each."""
    heads = {name: [M.chat(model, p, getattr(behavior, name)) for p in prompts] for name in ("on", "off")}
    for on, off in zip(heads["on"], heads["off"], strict=True):
        a, b = model.tok(on, add_special_tokens=False).input_ids, model.tok(off, add_special_tokens=False).input_ids
        if len(a) != len(b):
            raise ValueError("the two conditions' prompts do not line up token for token")
    got = M.replies(model, heads["on"] + heads["off"], max_new_tokens, batch_size)
    return Pairs(heads, {"on": got[: len(prompts)], "off": got[len(prompts) :]})


def batches(model: M.Model, p: Pairs, rows: int):
    """Batches of rows, each a pair's prompt with one of its replies forced, under on and under off alike: yields the
    pair of each row, its sign in the margin (1 for the on reply, −1 for the off reply), and the two batches."""
    every = [(i, name) for i in range(len(p)) for name in ("on", "off")]
    for start in range(0, len(every), rows):
        chunk = every[start : start + rows]
        made = {
            under: M.batch(model, [p.heads[under][i] for i, _ in chunk], [p.replies[name][i] for i, name in chunk])
            for under in ("on", "off")
        }
        sign = torch.tensor([1.0 if name == "on" else -1.0 for _, name in chunk], device=model.device)
        yield [i for i, _ in chunk], sign, made


def recorded(model: M.Model, b: M.Batch) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Every site's activations [rows, positions, width] over the batch, and each row's reply log-probability."""
    seen: list[torch.Tensor] = []

    def read(_site: M.Site, x: torch.Tensor) -> None:
        seen.append(x.detach())

    with torch.no_grad(), M.tap(model.sites, read):
        logprobs = M.reply_logprobs(model, b)[0]
    return seen, logprobs


def patched(model: M.Model, chosen: torch.Tensor, source: list[torch.Tensor] | torch.Tensor,
            reply: torch.Tensor | None = None):  # fmt: skip
    """While open, the chosen units take their values from source: a site's recorded activations, or a constant per
    unit [units] at every position. chosen is [units, bool], or [2, units] by place (prompt, reply) with reply
    [rows, positions] marking the batch's reply positions."""
    starts = {s.start: n for n, s in enumerate(model.sites)}
    sites = [s for s in model.sites if bool(chosen[..., s.span].any())]

    def swap(site: M.Site, x: torch.Tensor) -> torch.Tensor:
        value = source[starts[site.start]] if isinstance(source, list) else source[site.span]
        where = chosen[..., site.span]
        if where.dim() == 2:
            assert reply is not None
            where = torch.where(reply[..., None], where[1], where[0])
        return torch.where(where, value.to(x.dtype), x)

    return M.tap(sites, swap)


@torch.no_grad()
def margins(model: M.Model, p: Pairs, cells: Sequence[tuple[str, str, torch.Tensor]], rows: int) -> np.ndarray:
    """[2 + cells, pairs]: each pair's margin under on and under off with nothing patched, then under each cell, a cell
    being the condition of the input, the source of the values (on, off, or a constant [units]) and the units patched
    (patched). Both runs are recorded once per batch and every cell reuses them."""
    out = np.zeros((2 + len(cells), len(p)))
    for index, sign, made in batches(model, p, rows):
        record, plain = {}, {}
        for under in ("on", "off"):
            record[under], plain[under] = recorded(model, made[under])
        values = [plain["on"], plain["off"]]
        for under, source, chosen in cells:
            given = record[source] if isinstance(source, str) else source.to(model.device)
            with patched(model, chosen.to(model.device), given, made[under].reply):
                values.append(M.reply_logprobs(model, made[under])[0])
        for row, value in enumerate(values):
            np.add.at(out[row], index, (value * sign).double().cpu().numpy())
        del record
    return out


def attributed(model: M.Model, made: dict[str, M.Batch], sign: torch.Tensor, alphas: Sequence[float]) -> torch.Tensor:
    """[rows, 2, units]: each unit's integrated gradient over the input, row by row, over the prompt and over the reply.
    The input runs under off with the embeddings blended toward on's by each alpha; the margin's gradient with respect
    to a unit at a position is averaged over the alphas and times the unit's difference between the on and off runs
    there, summed over the place's positions."""
    on, _ = recorded(model, made["on"])
    off, _ = recorded(model, made["off"])
    delta = {s.start: a - b for s, a, b in zip(model.sites, on, off, strict=True)}
    del on, off
    score = torch.zeros(len(sign), 2, model.n_units, device=model.device)
    reply = made["off"].reply[..., None].float()
    embed = model.lm.get_input_embeddings()
    with torch.no_grad():
        target = embed(made["on"].ids)

    def keep(site: M.Site, x: torch.Tensor) -> None:
        def add(g: torch.Tensor) -> None:
            each = g.float() * delta[site.start].float()
            late = (each * reply).sum(1)
            score[:, 1, site.span] += late
            score[:, 0, site.span] += each.sum(1) - late

        x.register_hook(add)

    for alpha in alphas:

        def blend(_module, _args, got: torch.Tensor, alpha: float = alpha) -> torch.Tensor:
            return (got + alpha * (target - got)).detach().requires_grad_()

        hook = embed.register_forward_hook(blend)
        try:
            with torch.enable_grad(), M.tap(model.sites, keep):
                (M.reply_logprobs(model, made["off"])[0] * sign).sum().backward()
        finally:
            hook.remove()
    return (score / len(alphas)).cpu()


def attribute(model: M.Model, p: Pairs, alphas: Sequence[float], rows: int) -> torch.Tensor:
    """[pairs, 2, units]: each unit's integrated gradient over the input by place (attributed), summed over each pair's
    rows."""
    out = torch.zeros(len(p), 2, model.n_units)
    for index, sign, made in batches(model, p, rows):
        out.index_add_(0, torch.tensor(index), attributed(model, made, sign, alphas))
    return out


def top(score: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-score, kind="stable")[:k]


def random_like(score: np.ndarray, site: np.ndarray, k: int, seed: int) -> np.ndarray:
    """As many units as top(score, k) has at each site, drawn at random there."""
    rng = np.random.default_rng(seed)
    chosen = top(score, k)
    picks = [rng.choice(np.flatnonzero(site == s), size=int(n), replace=False)
             for s, n in zip(*np.unique(site[chosen], return_counts=True), strict=True)]  # fmt: skip
    return np.concatenate(picks) if picks else chosen


def mask(n_units: int, units: np.ndarray, inside: bool, places: bool = False) -> torch.Tensor:
    """[units, bool], or [2, units] for places: the units or places chosen, or every other one."""
    out = torch.zeros(2 * n_units if places else n_units, dtype=torch.bool)
    out[torch.from_numpy(np.asarray(units, dtype=np.int64))] = True
    out = out.view(2, n_units) if places else out
    return out if inside else ~out


def share(m: np.ndarray, on: np.ndarray, off: np.ndarray, picks: np.ndarray | None = None):
    """The mean margin as a share of the way from off's (0) to on's (1); with resampled pairs picks [resamples,
    pairs], also its 95% interval."""
    point = float((m.mean() - off.mean()) / (on.mean() - off.mean()))
    if picks is None:
        return round(point, 4)
    with np.errstate(divide="ignore", invalid="ignore"):  # a resample can hold one pair only
        again = (m[picks].mean(1) - off[picks].mean(1)) / (on[picks].mean(1) - off[picks].mean(1))
    low, high = np.nanpercentile(again, [2.5, 97.5])
    return round(point, 4), round(float(low), 4), round(float(high), 4)


def error(sufficiency: float, necessity: float) -> float:
    """A circuit's error: how far it is from carrying the behaviour alone, or from being all that carries it."""
    return max(abs(1 - sufficiency), abs(necessity))


def mediation(necessity: float, inject: float) -> float:
    """A circuit's error as a mediator: how much of the behaviour is left with its units patched, or missing with only
    its units brought in."""
    return max(abs(necessity), abs(1 - inject))


def error_area(sizes: Sequence[int], errors: Sequence[float]) -> float:
    """The errors of a ranking's first k units averaged over k evenly in log scale, by the trapezoidal rule."""
    x = np.log(np.asarray(sizes, dtype=float))
    y = np.asarray(errors, dtype=float)
    return round(float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum() / (x[-1] - x[0])), 4)


def stability(scores: torch.Tensor, k: int, resamples: int, seed: int) -> float:
    """The mean share of the first k units, scored [pairs, units] on pairs resampled with replacement, that are also
    among the first k scored on all pairs (Jaccard index)."""
    rng = np.random.default_rng(seed)
    full = set(top(scores.sum(0).numpy(), k).tolist())
    found = []
    for _ in range(resamples):
        counts = torch.from_numpy(np.bincount(rng.integers(0, len(scores), len(scores)), minlength=len(scores)))
        again = set(top((counts.float() @ scores).numpy(), k).tolist())
        found.append(len(full & again) / len(full | again))
    return round(float(np.mean(found)), 4)


def curves(model: M.Model, p: Pairs, chosen: dict, sizes: Sequence[int], rows: int, resamples: int, seed: int,
           places: bool = False) -> tuple[list[dict], dict]:  # fmt: skip
    """Every test for each named choice of units at each size, on the pairs p. chosen maps a name to a function of the
    size that gives the units, or the places when places is set. Returns a row per name, size and test with its share
    and interval, and the margins with nothing patched and with everything patched (closure)."""
    n = model.n_units
    cells, keys = [], []
    for name, pick in chosen.items():
        for k in sizes:
            units = pick(k)
            for test, (under, source, inside) in TESTS.items():
                cells.append((under, source, mask(n, units, inside, places)))
                keys.append((name, k, test))
    everything = torch.ones(n, dtype=torch.bool)
    cells += [("on", "off", everything), ("off", "on", everything)]
    got = margins(model, p, cells, rows)
    on, off = got[0], got[1]
    picks = np.random.default_rng(seed).integers(0, len(p), (resamples, len(p)))
    found = [{"ranking": name, "k": k, "test": test, "share": share(got[2 + c], on, off, picks)}
             for c, (name, k, test) in enumerate(keys)]  # fmt: skip
    plain = {"margins": {"on": round(float(on.mean()), 4), "off": round(float(off.mean()), 4)},
             "closure": {"on": share(got[-2], on, off), "off": share(got[-1], on, off)}}  # fmt: skip
    return found, plain


def errors(found: list[dict], names: Sequence[str], sizes: Sequence[int]) -> dict[str, dict[str, list[float]]]:
    """For each name, a circuit's error at each size, as planned (error) and as a mediator (mediation)."""
    at = {(r["ranking"], r["k"], r["test"]): r["share"][0] for r in found}
    return {
        name: {
            "planned": [round(error(at[name, k, "sufficiency"], at[name, k, "necessity"]), 4) for k in sizes],
            "mediator": [round(mediation(at[name, k, "necessity"], at[name, k, "inject"]), 4) for k in sizes],
        }
        for name in names
    }
