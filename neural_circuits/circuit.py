"""The circuit of a behaviour: every unit of the model, scored and ranked, and what its first k units are used for.

The recipe is the one first tried on Qwen3-0.6B. The behaviour is elicited by a system prompt and contrasted with a
baseline, on the same user prompts. A unit's activation is averaged over each reply, then over the prompts, in each
condition; its score is the size of the difference times the length of what the unit writes to the residual. No
gradient is involved.

A circuit keeps every unit, so its size is chosen afterwards: the first k units in rank order. They are used two
ways. To control, the difference of each is added to it (on) or taken from it (off) at every position. To monitor,
the activations are projected on the differences: the level is 0 where the units sit at their baseline means and 1
where they sit at their means under the behaviour.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior


@dataclass
class Circuit:
    """A row per unit, in the model's flat order. on and off are the unit's mean activation over the replies with
    and without the behaviour, std the spread of their difference across prompts, write the length of its write."""

    model: str
    behavior: str
    layer: np.ndarray
    kind: np.ndarray
    neuron: np.ndarray
    on: np.ndarray
    off: np.ndarray
    std: np.ndarray
    write: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        return self.on - self.off

    @property
    def score(self) -> np.ndarray:
        return np.abs(self.delta) * self.write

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
                **{name: getattr(self, name).astype(np.float32) for name in ("on", "off", "std", "write")},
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


def reply_means(model: M.Model, b: M.Batch) -> torch.Tensor:
    """[batch, units]: each unit's mean activation over each reply's positions."""
    weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
    means: dict[int, torch.Tensor] = {}

    def read(site: M.Site, x: torch.Tensor) -> None:
        means[site.start] = torch.einsum("btw,bt->bw", x.float(), weight)

    with M.tap(model.sites, read):
        M.forward(model, b)
    return torch.cat([means[s.start] for s in model.sites], dim=1)


def find(model: M.Model, behavior: Behavior, prompts: Sequence[str], max_new_tokens: int, batch_size: int):
    """The behaviour's circuit from the prompts, and the replies it was read on.

    Each prompt is answered under the system prompt that elicits the behaviour and under the baseline's; a pair
    counts when both replies are non-empty."""
    total = {name: torch.zeros(model.n_units, dtype=torch.float64) for name in ("on", "off", "sq")}
    pairs, record = 0, []
    for chunk in batched(prompts, batch_size):
        means, texts = {}, {}
        for name, system in (("on", behavior.on), ("off", behavior.off)):
            heads = [M.chat(model, prompt, system) for prompt in chunk]
            replies = M.reply(model, heads, max_new_tokens)
            means[name] = reply_means(model, M.batch(model, heads, replies)).double().cpu()
            texts[name] = [M.text(model, r) for r in replies]
        kept = torch.tensor([bool(a) and bool(b) for a, b in zip(texts["on"], texts["off"], strict=True)])
        pairs += int(kept.sum())
        total["on"] += means["on"][kept].sum(0)
        total["off"] += means["off"][kept].sum(0)
        total["sq"] += (means["on"][kept] - means["off"][kept]).pow(2).sum(0)
        record += [
            {"prompt": p, "on": a, "off": b, "kept": bool(k)}
            for p, a, b, k in zip(chunk, texts["on"], texts["off"], kept.tolist(), strict=True)
        ]
    if pairs == 0:
        raise ValueError("no prompt gave a reply in both conditions")
    on, off = total["on"] / pairs, total["off"] / pairs
    std = (total["sq"] / pairs - (on - off).pow(2)).clamp_min(0).sqrt()
    circuit = Circuit(
        model=model.id,
        behavior=behavior.name,
        layer=np.concatenate([np.full(s.width, s.layer) for s in model.sites]),
        kind=np.concatenate([np.full(s.width, s.kind) for s in model.sites]),
        neuron=np.concatenate([np.arange(s.width) for s in model.sites]),
        on=on.float().numpy(),
        off=off.float().numpy(),
        std=std.float().numpy(),
        write=model.write_norms().numpy(),
        info={"pairs": pairs, "max_new_tokens": max_new_tokens},
    )
    return circuit, record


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
