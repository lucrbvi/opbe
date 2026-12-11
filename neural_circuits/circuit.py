"""The circuit of a behaviour: every unit of the model, scored and ranked, and what its first k units are used for.

The behaviour is elicited by a system prompt and contrasted with a baseline, on the same user prompts. A unit's
activation is averaged in each condition, over the prompts, at one place: over each reply (reply), or at the prompt's
last position, before the reply starts (decision). Its difference between the conditions is then scored three ways:

    write   the size of the difference times the length of what the unit writes to the residual
    toward  the unit's exact share of the behaviour's direction: the differences of all units, written to the
            residual, add up to one vector v, and the unit gives the difference times its write along v
    grad    the difference times the gradient of how much likelier the behaviour's reply is than the baseline's,
            with respect to a push of the unit at every position: to first order, what pushing it does
    ig      the same gradient averaged along the path that pushes every unit from its condition to the other's
            (integrated gradients): the units' shares add up to what that whole push does (integrated)

Units are ranked by grad unless said: on French it turns the behaviour on and off with 100 units, cleanly, where
write needs 1,000 and mixes languages (scores_french_qwen35_9b).

A circuit keeps every unit, so its size is chosen afterwards: the first k units in rank order. They are used two
ways. To control, the difference of each is added to it (on) or taken from it (off) at every position. To monitor,
the activations are projected on the differences: the level is 0 where the units sit at their baseline means and 1
where they sit at their means under the behaviour.
"""

import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior

SCORES = ("write", "toward", "grad")
BY = "grad"  # the score units are ranked by unless said
PLACES = ("reply", "decision")
GRAD_ROWS = 16  # rows a gradient pass takes at once: a backward pass holds every layer's activations
# padded tokens a gradient pass takes at once, rows times its longest row: 16 rows of 196 tokens (prompts written by
# LLMs and replies of 96 tokens) ran out of the L40S's 44 GB, 16 rows of 136 did not (premises_found_qwen35_9b)
GRAD_TOKENS = 2048


@dataclass
class Circuit:
    """A row per unit, in the model's flat order. on and off are the unit's mean activation with and without the
    behaviour, std the spread of their difference across prompts, write the length of its write, toward its write
    along the behaviour's direction, grad the gradient of the behaviour's reply over the baseline's, ig that gradient
    integrated (integrated), when measured. info["by"] names the score the units are ranked by, BY unless said."""

    model: str
    behavior: str
    layer: np.ndarray
    kind: np.ndarray
    neuron: np.ndarray
    on: np.ndarray
    off: np.ndarray
    std: np.ndarray
    write: np.ndarray
    toward: np.ndarray | None = None
    grad: np.ndarray | None = None
    ig: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        return self.on - self.off

    @property
    def score(self) -> np.ndarray:
        by = self.info.get("by", BY)
        if by == "write":
            return np.abs(self.delta) * self.write
        column = getattr(self, by)
        if column is None:
            raise ValueError(f"this circuit has no {by} column")
        return self.delta * column

    def by(self, score: str) -> "Circuit":
        """The same circuit, ranked by another score."""
        return replace(self, info=self.info | {"by": score})

    def order(self) -> np.ndarray:
        """Unit indices from the highest score down."""
        return np.argsort(-self.score, kind="stable")

    def top(self, k: int) -> np.ndarray:
        return self.order()[:k]

    def random(self, k: int, seed: int) -> np.ndarray:
        """As many units as top(k) has at each site, drawn at random there: the control for a circuit of size k."""
        rng = np.random.default_rng(seed)
        site = self.layer.astype(np.int64) * 2 + (self.kind == "mlp")
        chosen = self.top(k)
        picks = [
            rng.choice(np.flatnonzero(site == s), size=int(count), replace=False)
            for s, count in zip(*np.unique(site[chosen], return_counts=True), strict=True)
        ]
        return np.concatenate(picks) if picks else chosen

    def push(self, units: np.ndarray, scale: float | np.ndarray = 1.0) -> torch.Tensor:
        """The push [units of the model] that moves the chosen units by scale times their difference: 1 turns the
        behaviour on, -1 turns it off, and an array sets each chosen unit on its own."""
        out = np.zeros_like(self.on)
        out[units] = scale * self.delta[units]
        return torch.from_numpy(out)

    def save(self, path: Path) -> None:
        table = pa.table(
            {
                "layer": self.layer.astype(np.int16),
                "kind": pa.array(self.kind.tolist()).dictionary_encode(),
                "neuron": self.neuron.astype(np.int32),
                **{
                    name: getattr(self, name).astype(np.float32)
                    for name in ("on", "off", "std", "write", "toward", "grad", "ig")
                    if getattr(self, name) is not None
                },
            }
        )
        meta = {"model": self.model, "behavior": self.behavior, "info": self.info}
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata({"circuit": json.dumps(meta)}), path, compression="zstd")

    @classmethod
    def load(cls, path: Path) -> "Circuit":
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[b"circuit"])
        cols = {name: np.array(table.column(name).to_numpy(zero_copy_only=False)) for name in table.column_names}
        cols["kind"] = np.asarray(table.column("kind").to_pylist())
        return cls(meta["model"], meta["behavior"], info=meta["info"], **cols)


def means(model: M.Model, b: M.Batch) -> dict[str, torch.Tensor]:
    """[batch, units] at each place: each unit's mean activation over each reply's positions (reply), and its
    activation at the prompt's last position (decision)."""
    weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
    rows = torch.arange(len(b.ids), device=b.ids.device)
    seen: dict[str, dict[int, torch.Tensor]] = {place: {} for place in PLACES}

    def read(site: M.Site, x: torch.Tensor) -> None:
        seen["reply"][site.start] = torch.einsum("btw,bt->bw", x.float(), weight)
        seen["decision"][site.start] = x[rows, b.last].float()

    with M.tap(model.sites, read):
        M.forward(model, b, keep=1)
    return {place: torch.cat([seen[place][s.start] for s in model.sites], dim=1) for place in PLACES}


def passes(model: M.Model, prompts: Sequence[str], answers: Sequence[Sequence[int]], at_once: int) -> list[list[int]]:
    """The rows cut into passes, longest first: at most at_once rows a pass, and at most GRAD_TOKENS padded tokens
    unless a single row holds more."""
    size = [
        len(model.tok(p, add_special_tokens=False).input_ids) + len(a) for p, a in zip(prompts, answers, strict=True)
    ]
    return M.packed(size, at_once, GRAD_TOKENS)


def gradient(model: M.Model, heads: dict, replies: dict, rows: Sequence[int], at_once: int = GRAD_ROWS,
             push: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """[units]: summed over the rows and over both conditions' prompts, the gradient of the log-probability of the
    reply given under the behaviour minus that of the baseline's reply. Each of the four pairs of a prompt and a reply
    is one row of a batch, weighted by its sign, cut into passes longest first (passes). Where both conditions share
    the prompt, as when the behaviour comes out on its own, its two pairs are read once at twice the weight. With a
    push [units], the baseline's prompts are read pushed by it and the behaviour's by its opposite, each moved toward
    the other condition."""
    pairs = []
    for i in rows:
        contexts = ("on",) if heads["on"][i] == heads["off"][i] else ("on", "off")
        pairs += [(context, name, sign * 2 / len(contexts), i) for context in contexts
                  for name, sign in (("on", 1.0), ("off", -1.0))]  # fmt: skip
    prompts = [heads[context][i] for context, _, _, i in pairs]
    answers = [replies[name][i] for _, name, _, i in pairs]
    total = torch.zeros(model.n_units)
    for part in passes(model, prompts, answers, at_once):
        b = M.batch(model, [prompts[j] for j in part], [answers[j] for j in part])
        toward = [int(pairs[j][0] == "on") for j in part]
        moved = nullcontext() if push is None else M.steer(model, torch.stack([push, -push]), toward)
        with moved:
            total += M.sensitivity(model, b, weights=torch.tensor([pairs[j][2] for j in part]))
    return total


def integrated(model: M.Model, heads: dict, replies: dict, rows: Sequence[int], delta: torch.Tensor,
               steps: int) -> torch.Tensor:  # fmt: skip
    """[units]: gradient()'s, averaged along the path that pushes every unit by a share of delta, from none to all of
    it, at the middles of steps equal parts. Times delta it is each unit's integrated gradient, its share of what the
    whole push does to the margin of gradient(): what the baseline's prompts gain pushed by delta, plus what the
    behaviour's lose pushed by its opposite. The shares add up to that, up to the error of the steps."""
    alphas = [(i + 0.5) / steps for i in range(steps)]
    return torch.stack([gradient(model, heads, replies, rows, push=a * delta) for a in alphas]).mean(0)


def measure(model: M.Model, behavior: str, heads: dict, replies: dict, batch_size: int, info: dict) -> dict:
    """The circuits of a contrast, by place. heads and replies hold, for on, off and any other baseline, one prompt
    and its non-empty reply per row, the rows lined up. reply and decision contrast on with off; pooled, when there
    are other baselines, contrasts on over the reply with all the baselines together. The gradient is the same for
    all three: it is taken against off."""
    rows: dict[tuple[str, str], list[torch.Tensor]] = {(n, p): [] for n in heads for p in PLACES}
    grad = torch.zeros(model.n_units)
    count = len(heads["on"])
    if count == 0:
        raise ValueError("no row to contrast")
    for chunk in batched(range(count), batch_size):
        for name in heads:
            b = M.batch(model, [heads[name][i] for i in chunk], [replies[name][i] for i in chunk])
            read = means(model, b)
            for place in PLACES:
                rows[name, place].append(read[place].cpu())
        grad += gradient(model, heads, replies, chunk)
    got = {key: torch.cat(parts).double() for key, parts in rows.items()}
    contrasts = {place: (got["on", place], got["off", place]) for place in PLACES}
    baselines = [name for name in heads if name != "on"]
    if len(baselines) > 1:
        contrasts["pooled"] = (got["on", "reply"], torch.stack([got[name, "reply"] for name in baselines]).mean(0))
    base: dict[str, Any] = {
        "model": model.id,
        "behavior": behavior,
        "layer": np.concatenate([np.full(s.width, s.layer) for s in model.sites]),
        "kind": np.concatenate([np.full(s.width, s.kind) for s in model.sites]),
        "neuron": np.concatenate([np.arange(s.width) for s in model.sites]),
        "write": model.write_norms().numpy(),
        "grad": (grad / (2 * count)).numpy(),
    }
    circuits = {}
    for place, (on, off) in contrasts.items():
        delta = (on - off).mean(0)
        v = torch.stack([w.float() for w in M.written(model, delta.float())]).sum(0)
        circuits[place] = Circuit(
            **base,
            on=on.mean(0).float().numpy(),
            off=off.mean(0).float().numpy(),
            std=(on - off).std(0, correction=0).float().numpy(),
            toward=M.along(model, v / v.norm().clamp_min(1e-30)).numpy(),
            info={**info, "pairs": count, "place": place, "by": BY},
        )
    return circuits


def find(model: M.Model, behavior: Behavior, prompts: Sequence[str], max_new_tokens: int, batch_size: int):
    """The behaviour's circuits from the prompts, by place (see measure), and the replies they were read on.

    Each prompt is answered under the system prompt that elicits the behaviour and under every baseline's; it counts
    when all its replies are non-empty."""
    systems = {"on": behavior.on, "off": behavior.off} | {f"other{i}": s for i, s in enumerate(behavior.others)}
    heads = {name: [M.chat(model, prompt, system) for prompt in prompts] for name, system in systems.items()}
    got = iter(M.replies(model, [h for name in systems for h in heads[name]], max_new_tokens, batch_size))
    replies = {name: [next(got) for _ in prompts] for name in systems}
    kept = [i for i in range(len(prompts)) if all(replies[name][i] for name in systems)]
    record = [{"prompt": p, **{name: M.text(model, replies[name][i]) for name in systems}, "kept": i in kept}
              for i, p in enumerate(prompts)]  # fmt: skip
    if not kept:
        raise ValueError("no prompt gave a reply in every condition")
    lined = lambda table: {name: [table[name][i] for i in kept] for name in systems}  # noqa: E731
    circuits = measure(model, behavior.name, lined(heads), lined(replies), batch_size,
                       {"max_new_tokens": max_new_tokens})  # fmt: skip
    return circuits, record


class Monitor:
    """Reads a circuit while open. After a forward pass, level is [batch, position], the circuit's level there;
    by_layer [batch, position, layers] splits it by the layer its units sit in; watched [batch, position, n] gives
    the watched units one by one, each 0 at its baseline mean and 1 at its mean under the behaviour."""

    def __init__(self, model: M.Model, circuit: Circuit, units: np.ndarray, watch: np.ndarray | None = None):
        delta = np.zeros_like(circuit.on)
        delta[units] = circuit.delta[units]
        weight = torch.from_numpy(delta / max(float((delta**2).sum()), 1e-30))
        off = torch.from_numpy(circuit.off)
        self.model = model
        self.sites = [s for s in model.sites if bool(weight[s.span].any())]
        self.weight = {s.start: weight[s.span].to(model.device) for s in self.sites}
        self.off = {s.start: off[s.span].to(model.device) for s in model.sites}
        watch = np.zeros(0, dtype=np.int64) if watch is None else watch
        starts = np.array([s.start for s in model.sites])
        home = np.searchsorted(starts, watch, side="right") - 1
        self.watch = [
            (model.sites[h], int(u - starts[h]), float(circuit.delta[u])) for h, u in zip(home, watch, strict=True)
        ]
        self.parts: dict[int, torch.Tensor] = {}
        self.seen: dict[tuple[int, int], torch.Tensor] = {}
        self._tap = None

    def _read(self, site: M.Site, x: torch.Tensor) -> None:
        moved = x.float() - self.off[site.start]
        if site.start in self.weight:
            self.parts[site.start] = moved @ self.weight[site.start]
        for home, column, delta in self.watch:
            if home is site:
                self.seen[(site.start, column)] = moved[..., column] / (delta or 1.0)

    def __enter__(self) -> "Monitor":
        watched = {id(home): home for home, _, _ in self.watch}
        sites = {id(s): s for s in self.sites} | watched
        self._tap = M.tap(list(sites.values()), self._read)
        self._tap.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        assert self._tap is not None
        self._tap.__exit__(*exc)

    @property
    def by_layer(self) -> torch.Tensor:
        some = next(iter(self.parts.values()))
        out = torch.zeros(*some.shape, self.model.n_layers, device=some.device)
        for site in self.sites:
            out[..., site.layer] += self.parts[site.start]
        return out

    @property
    def level(self) -> torch.Tensor:
        return self.by_layer.sum(-1)

    @property
    def watched(self) -> torch.Tensor:
        return torch.stack([self.seen[(home.start, column)] for home, column, _ in self.watch], dim=-1)
