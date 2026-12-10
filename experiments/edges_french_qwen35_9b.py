"""The edges between units of the French circuit on Qwen3.5-9B: which earlier units move the ones that write French.

scores_french_qwen35_9b gave the reply circuit, with each unit's difference between French and English. Here the
first units by write, which sit in the last layers and write French words, are the targets. A target's edge from
an earlier unit is that unit's difference times the gradient of the target's mean activation over the English
replies with respect to a push of it at every position: to first order, how far moving that one unit from English
to French moves the target. The targets' strongest sources are then targets in turn, for a second level.

The edges are checked by pushing a target's first 10 and 100 sources by their differences together, on the same
English replies, and measuring how far the target moves, against the sum of their edges. Each source is placed by
its layer and by whether it is among the first 1,000 units of the reply and decision circuits by grad. The graph
keeps Neuron Lens's labels of its units.

What the run of 2026-12-10 (commit a5c589f) showed, 10 targets and 12 second-level ones. There is no sparse graph
of units: half of a target's edges, by size, take 9,000 to 31,000 sources, and 80% take 60,000 to 130,000. On top
of that spread sit a few hubs. The first unit of the circuit, attention neuron 1060 of layer 28, is the strongest
or second strongest source of 8 of the 9 other targets, and attention neuron 1249 of layer 21 comes back as a source at
both levels: layers 19 and 20, then 21, then 24 to 28, then 28's hub, then the neurons of layers 30 and 31 that
write French. The sources are the units grad ranks first: 36% to 75% of a target's first 100 sources are among the
first 1,000 units of the reply circuit by grad, which hold 0.2% of the units. The edges do not add up: for half the
targets their sum is far from the target's own difference, and pushing a target's first 100 sources together moves
it by its whole difference (27.2 for the hub, whose difference is 26.9; 16.9 for 17.4; 20.1 for 14.3) while their
edges add up to -1.2, -1.0 and -0.4. At the English replies the gradient misses what a hundred units do together:
moved together they turn the targets on as French does, on English text. The edges of a target's first 10 sources
predict their push within 30% for 5 of the 10 targets; those of its first 100, for 2.

    uv run modal run scripts/modal_run.py --experiment edges_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from contextlib import nullcontext
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import french
from neural_circuits.circuit import GRAD_ROWS, Circuit
from neural_circuits.run import OUT, Clock

NAME = "edges_french_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "scores_french_qwen35_9b"
FIND, TOKENS = 32, 24
TARGETS = 10  # first units by write
WIDTH = 3  # sources of each target that become targets of the second level
KEPT = 10  # sources of each target kept in the graph
CHECKS = (10, 100)
K = 1000


def activations(model: M.Model, b: M.Batch, units: list[int], push: torch.Tensor | None) -> torch.Tensor:
    """[units]: each unit's activation summed over the replies' positions, while the push, if any, is applied."""
    seen = {}
    wanted = [(s, u) for u in units for s in model.sites if s.start <= u < s.span.stop]

    def read(site: M.Site, x: torch.Tensor) -> None:
        for home, u in wanted:
            if home is site:
                seen[u] = float((x[..., u - site.start].float() * b.reply).sum())

    sites = list({id(s): s for s, _ in wanted}.values())
    with M.steer(model, push) if push is not None else nullcontext(), M.tap(sites, read):
        M.forward(model, b)
    return torch.tensor([seen[u] for u in units])


def run(device: str, out: Path, batch_size: int, loaded: M.Model | None = None) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = loaded or M.load(MODEL, device)
    reply = Circuit.load(out / SOURCE / "circuit.reply.parquet")
    decision = Circuit.load(out / SOURCE / "circuit.decision.parquet")
    clock.lap("load")

    behavior = french()
    heads = [M.chat(model, prompt, behavior.off) for prompt in behavior.prompts[:FIND]]
    replies = [r for chunk in batched(heads, batch_size) for r in M.reply(model, list(chunk), TOKENS)]
    parts = [M.batch(model, [heads[i] for i in rows], [replies[i] for i in rows])
             for rows in batched(range(len(heads)), GRAD_ROWS)]  # fmt: skip
    tokens = float(sum(int(b.reply.sum()) for b in parts))
    delta = torch.from_numpy(reply.delta)
    starts = np.array([s.start for s in model.sites])

    def edges(target: int) -> torch.Tensor:
        """[units]: every unit's edge to the target; zero from the target's own site and later ones."""
        grad = torch.stack([M.sensitivity(model, b, target) for b in parts]).sum(0) / tokens
        home = starts[np.searchsorted(starts, target, side="right") - 1]
        grad[home:] = 0
        return delta * grad

    first = reply.by("write").top(TARGETS).tolist()
    found: dict[int, torch.Tensor] = {}
    for target in first:
        found[target] = edges(target)
    second = []
    for target in first:
        for source in torch.argsort(-found[target].abs())[:WIDTH].tolist():
            if source not in found and source not in second:
                second.append(source)
    for target in second:
        found[target] = edges(target)
    clock.lap("edges")

    grad_reply, grad_decision = set(reply.by("grad").top(K).tolist()), set(decision.by("grad").top(K).tolist())
    rows: list[dict] = []
    for target, e in found.items():
        order = torch.argsort(-e.abs())
        share = (e.abs()[order].cumsum(0) / e.abs().sum().clamp_min(1e-30)).numpy()
        row = {
            "target": target,
            "level": 1 if target in first else 2,
            "delta": round(float(delta[target]), 4),
            "edges_sum": round(float(e.sum()), 4),
            "sources_for_half": int(np.searchsorted(share, 0.5)) + 1,
            "sources_for_most": int(np.searchsorted(share, 0.8)) + 1,
            "mean_source_layer": round(float((reply.layer[order[:100]]).mean()), 1),
            "in_reply_grad": round(float(np.mean([int(s) in grad_reply for s in order[:100].tolist()])), 2),
            "in_decision_grad": round(float(np.mean([int(s) in grad_decision for s in order[:100].tolist()])), 2),
            "sources": [{"unit": int(s), "edge": round(float(e[s]), 4)} for s in order[:KEPT].tolist()],
        }
        if target in first:
            plain = sum(activations(model, b, [target], None) for b in parts) / tokens
            for n in CHECKS:
                chosen = order[:n].numpy()
                moved = sum(activations(model, b, [target], reply.push(chosen)) for b in parts) / tokens
                row[f"pushed_{n}"] = {"predicted": round(float(e[order[:n]].sum()), 4),
                                      "measured": round(float(moved - plain), 4)}  # fmt: skip
        rows.append(row)
    clock.lap("check")

    units = sorted(set(found) | {int(s) for e in found.values() for s in torch.argsort(-e.abs())[:KEPT].tolist()})
    named = export.labels(reply, np.array(units))
    nodes = {
        u: {"layer": int(reply.layer[u]), "kind": str(reply.kind[u]), "neuron": int(reply.neuron[u]),
            "delta": round(float(reply.delta[u]), 4), "in_reply_grad": u in grad_reply,
            "in_decision_grad": u in grad_decision, "labels": named.get(u)}
        for u in units
    }  # fmt: skip
    summary = {"tokens": tokens, "targets": rows, "nodes": nodes}
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    nodes = [{"unit": int(u), **node} for u, node in summary["nodes"].items()]
    edges = [{"source": source["unit"], "target": row["target"], "edge": source["edge"]}
             for row in summary["targets"] for source in row["sources"]]  # fmt: skip
    targets = [{key: value for key, value in row.items() if key != "sources"} for row in summary["targets"]]
    layers = max(node["layer"] for node in nodes) + 1
    return {"model": MODEL, "sections": [export.graph("The units that move the units writing French", layers, nodes,
                                                      edges, targets)]}  # fmt: skip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
