"""What the explorer in web/ shows of an experiment, written beside its results.

Every experiment gets a view.json: its sections, each of one kind (rankings, control, table, replies, graph), built
by the functions below from what the run wrote, without a GPU. index.json, one level up, lists the experiments.

The experiments made by run.py also write a whole circuit page. circuit.json: the experiment, the model's sites and
the circuit's first units with Neuron Lens's labels of their two poles. ranks.bin: a little-endian int32 per unit in
the model's flat order, its rank from 1 with the sign of its difference (positive: the behaviour raises the unit).
traces.json: a few prompts token by token, with and without the circuit pushed.
"""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import numpy as np
import pyarrow.parquet as pq
from neuron_lens import arch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior
from neural_circuits.circuit import Circuit, Monitor
from neural_circuits.evaluate import SETS, answers

LABEL_DIRS = {"mlp": "neurons", "attn": "attn_neurons"}
LABEL_COLUMNS = ("fires", "fires_conf", "writes", "writes_conf")


def labels(circuit: Circuit, units: np.ndarray) -> dict[int, dict]:
    """Neuron Lens's labels for both poles of the units, read from the model's catalog on the Hub."""
    from huggingface_hub import hf_hub_download

    dataset, stem = arch.homes(circuit.model)[1], arch.stem(circuit.model)
    out: dict[int, dict] = {}
    tables = sorted({(int(circuit.layer[u]), str(circuit.kind[u])) for u in units})
    for layer, kind in tables:
        name = f"{stem}/{LABEL_DIRS[kind]}/labels/L{layer:02d}.parquet"
        rows = pq.read_table(hf_hub_download(dataset, name, repo_type="dataset")).to_pylist()
        by_pole = {(row["neuron"], row["pole"]): {c: row[c] for c in LABEL_COLUMNS} for row in rows}
        for u in units:
            if int(circuit.layer[u]) == layer and circuit.kind[u] == kind:
                neuron = int(circuit.neuron[u])
                out[int(u)] = {"plus": by_pole.get((neuron, 1)), "minus": by_pole.get((neuron, -1))}
    return out


def summary(model: M.Model, behavior: Behavior, circuit: Circuit, listed: int, labelled: bool, info: dict) -> dict:
    order = circuit.top(listed)
    named = labels(circuit, order) if labelled else {}
    units = [
        {
            "rank": rank + 1,
            "layer": int(circuit.layer[u]),
            "kind": str(circuit.kind[u]),
            "neuron": int(circuit.neuron[u]),
            **{name: round(float(getattr(circuit, name)[u]), 4) for name in ("on", "off", "std", "write", "score")},
            "labels": named.get(int(u)),
        }
        for rank, u in enumerate(order)
    ]
    return {
        **info,
        "model": circuit.model,
        "slug": arch.stem(circuit.model),
        "behavior": {"name": behavior.name, "title": behavior.title, "on": behavior.on, "off": behavior.off},
        "layers": model.n_layers,
        "sites": [{"layer": s.layer, "kind": s.kind, "width": s.width, "start": s.start} for s in model.sites],
        "units": units,
    }


def ranks(circuit: Circuit) -> bytes:
    rank = np.empty(len(circuit.on), dtype=np.int32)
    rank[circuit.order()] = np.arange(1, len(rank) + 1)
    return (rank * np.where(circuit.delta < 0, -1, 1)).astype("<i4").tobytes()


def traces(
    model: M.Model,
    behavior: Behavior,
    circuit: Circuit,
    k: int,
    prompts: Mapping[str, Sequence[str]],
    watch: int,
    max_new_tokens: int,
    batch_size: int,
) -> dict:
    """Each prompt as it is and with the circuit pushed against its set: on under the baseline, off elsewhere."""
    units, watched = circuit.top(k), circuit.top(watch)
    out = []
    for name in SETS:
        steered = 1 if name == "off" else -1
        variants = []
        for scale in (0, steered):
            push = circuit.push(units, float(scale)) if scale else None
            samples = answers(model, behavior, name, prompts[name], push, max_new_tokens, batch_size)
            b = M.batch(model, [s.head for s in samples], [s.reply for s in samples])
            pushed = nullcontext() if push is None else M.steer(model, push)
            with pushed, Monitor(model, circuit, units, watched) as monitor:
                M.forward(model, b)
                level, by_layer, seen = monitor.level.cpu(), monitor.by_layer.cpu(), monitor.watched.cpu()
            rows = []
            for row, sample in enumerate(samples):
                keep = b.mask[row].bool().cpu()
                rows.append(
                    {
                        "steer": scale,
                        "reply": sample.text,
                        "present": sample.present,
                        "tokens": [model.tok.decode([t]) for t in b.ids[row][keep].tolist()],
                        "reply_start": int(keep.sum()) - len(sample.reply),
                        "level": [round(v, 3) for v in level[row][keep].tolist()],
                        "by_layer": [[round(v, 3) for v in line] for line in by_layer[row][keep].tolist()],
                        "watched": [[round(v, 2) for v in line] for line in seen[row][keep].tolist()],
                    }
                )
            variants.append(rows)
        for index, prompt in enumerate(prompts[name]):
            out.append({"set": name, "prompt": prompt, "variants": [rows[index] for rows in variants]})
    return {"k": k, "watched": [int(u) for u in watched], "traces": out}


# The views. An experiment's view.json is what the explorer shows of it: a list of sections, each of one kind, built
# from the files the run wrote, on any machine and without a GPU (scripts/views.py). The page draws each kind with
# one component; web/src/lib/data.ts mirrors these shapes.


def sites(circuit: Circuit) -> list[dict]:
    """The model's sites, read off a circuit's rows: each run of rows of one layer and kind."""
    cut = np.flatnonzero((np.diff(circuit.layer) != 0) | (circuit.kind[1:] != circuit.kind[:-1])) + 1
    starts, ends = np.concatenate([[0], cut]), np.concatenate([cut, [len(circuit.layer)]])
    return [{"layer": int(circuit.layer[a]), "kind": str(circuit.kind[a]), "width": int(b - a), "start": int(a)}
            for a, b in zip(starts, ends, strict=True)]  # fmt: skip


def unit(circuit: Circuit, u: int, named: Mapping[int, dict]) -> dict:
    return {"unit": int(u), "layer": int(circuit.layer[u]), "kind": str(circuit.kind[u]),
            "neuron": int(circuit.neuron[u]), "on": round(float(circuit.on[u]), 4),
            "off": round(float(circuit.off[u]), 4), "labels": named.get(int(u))}  # fmt: skip


def rankings(title: str, ranked: Mapping[str, Circuit], k: int, listed: int = 40) -> dict:
    """Where each ranking's first k units sit, its first listed ones with their labels, and how many of its first k
    each pair of rankings shares."""
    first = next(iter(ranked.values()))
    tops = {name: c.top(k) for name, c in ranked.items()}
    named = labels(first, np.unique(np.concatenate([top[:listed] for top in tops.values()])))
    return {
        "kind": "rankings",
        "title": title,
        "k": k,
        "layers": int(first.layer.max()) + 1,
        "sites": sites(first),
        "rankings": [
            {"name": name, "top": tops[name].tolist(), "units": [unit(c, u, named) for u in tops[name][:listed]]}
            for name, c in ranked.items()
        ],  # fmt: skip
        "overlap": {
            a: {b: round(len(np.intersect1d(ta, tb)) / k, 3) for b, tb in tops.items()} for a, ta in tops.items()
        },
    }


def control(title: str, rows: Sequence[dict], tries: Mapping[str, str],
            reference: Mapping[str, float | None] | None = None) -> dict:  # fmt: skip
    """The rows of evaluate.compare: what each ranking's first units did when pushed, against the controls. tries
    names each column; reference, if given, is the fluency of the model's own replies in the condition aimed at."""
    reference = reference or {}
    tried = [{"key": key, "title": t, "reference": reference.get(key)} for key, t in tries.items()]
    return {"kind": "control", "title": title, "tries": tried, "rows": list(rows)}


def table(title: str, columns: Sequence[str], rows: Mapping[str, Sequence[float | None]], shade: bool = True) -> dict:
    """Numbers by row and column; shaded, a cell is filled as far as its value goes from 0 to 1."""
    return {"kind": "table", "title": title, "columns": list(columns), "shade": shade,
            "rows": [{"name": name, "cells": list(cells)} for name, cells in rows.items()]}  # fmt: skip


def replies(title: str, prompts: Mapping[str, Sequence[str]], shown: Mapping[str, dict],
            tries: Mapping[str, tuple[str, str]]) -> dict:  # fmt: skip
    """The replies of evaluate.compare beside their prompts. tries gives each column its title and the set it was
    asked on; shown["plain"] holds the replies of each set with nothing pushed."""
    return {
        "kind": "replies",
        "title": title,
        "tries": [
            {"key": key, "title": t, "prompts": list(prompts[asked]), "plain": shown["plain"][asked]}
            for key, (t, asked) in tries.items()
        ],  # fmt: skip
        "pushed": {name: got for name, got in shown.items() if name != "plain"},
    }


def samples(title: str, groups: Mapping[str, str], items: Sequence[dict], labels: tuple[str, str, str],
            tags: Mapping[str, str], kept: str) -> dict:  # fmt: skip
    """Prompts and the model's replies, as judges labelled them. groups titles each group an item may belong to;
    an item has its group, prompt, note, whether it was kept, tags (what the judges said of the prompt, by check),
    and its replies, each with its text, its label and an extra word or None. labels are the words for a reply
    that shows the behaviour, one that does not and one not told apart; tags says what each check asks, kept why
    a prompt is kept."""
    said = {"yes": True, "no": False, "unclear": None}
    shown = [i | {name: sum(r["label"] is value for r in i["replies"]) for name, value in said.items()} for i in items]
    return {"kind": "samples", "title": title, "groups": [{"key": k, "title": t} for k, t in groups.items()],
            "labels": dict(zip(("yes", "no", "none"), labels, strict=True)), "tags": dict(tags), "kept": kept,
            "items": shown}  # fmt: skip


def graph(title: str, layers: int, nodes: Sequence[dict], edges: Sequence[dict], targets: Sequence[dict]) -> dict:
    """Units as nodes and edges between them: each edge moves its target by its value, to first order."""
    return {"kind": "graph", "title": title, "layers": layers, "nodes": list(nodes), "edges": list(edges),
            "targets": list(targets)}  # fmt: skip
