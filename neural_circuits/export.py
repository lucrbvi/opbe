"""What the explorer in web/ shows of a circuit, written beside the circuit itself.

circuit.json: the experiment, the model's sites and the circuit's first units with Neuron Lens's labels of their two
poles. ranks.bin: a little-endian int32 per unit in the model's flat order, its rank from 1 with the sign of its
difference (positive: the behaviour raises the unit). traces.json: a few prompts token by token, with and without
the circuit pushed. index.json, one level up, lists the circuits found there.
"""

import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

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


def write_index(root: Path) -> None:
    """index.json: one line of facts per circuit found under root."""
    entries = []
    for path in sorted(root.glob("*/circuit.json")):
        circuit = json.loads(path.read_text())
        curve = json.loads((path.parent / "eval.json").read_text())["curve"]
        at_k = next((row for row in curve if row["k"] == circuit["k"] and row["units"] == "circuit"), None)
        entries.append(
            {
                "name": path.parent.name,
                "model": circuit["model"],
                "slug": circuit["slug"],
                "behavior": circuit["behavior"],
                "k": circuit["k"],
                "units": sum(site["width"] for site in circuit["sites"]),
                "created": circuit["created"],
                "at_k": at_k,
            }
        )
    (root / "index.json").write_text(json.dumps(entries, indent=1))
