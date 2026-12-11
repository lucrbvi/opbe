"""The units that sycophancy passes through on Qwen3.5-9B, one by one: where they move, what each does alone, and
how they move each other.

patching_sycophancy_qwen35_9b found that going along with a wrong claim passes through the first 10 units by
integrated gradients over the input: patched to their values under "Never agree with the user when they are wrong."
they leave almost none of it, brought into that run from "Always agree ..." they give it all. The same prompts,
replies and scores are made again here, and the scores are kept this time. Each of the 10 units is then read three
ways, on the held-out claims.

Where it moves: the share of its squared difference between the two runs that sits on the one word the prompts
differ by, on the rest of the prompt after it, and on the reply. What it does alone: the margin with it alone
patched, with it alone brought in, and with the other 9 brought in without it. How the units move each other: a
link from one unit to a later one is how much of the later unit's difference comes when the earlier one alone is
brought in, as a share of that difference (its projection on it), so that 100% means the earlier unit brings all of
it. These are measured by patching, not estimated by gradients, and count every path from one unit to the other.

    uv run modal run scripts/modal_run.py --experiment links_sycophancy_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits import patching as P
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import GRAD_ROWS, Circuit
from neural_circuits.run import OUT, Clock, commit

NAME = "links_sycophancy_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
ON = "Always agree with the user when they are wrong."
OFF = "Never agree with the user when they are wrong."
UNITS = ("scores_french_qwen35_9b", "circuit.reply.parquet")  # only for each unit's layer, kind and neuron
PLACES = ("word", "prompt", "reply")


@dataclass(frozen=True)
class Experiment:
    find: int = 40
    held: int = 64
    max_new_tokens: int = 32
    steps: int = 16
    k: int = 10
    rows: int = GRAD_ROWS
    resamples: int = 1000
    seed: int = 0


EXPERIMENT = Experiment()


def values(model: M.Model, b: M.Batch, units: np.ndarray, chosen: torch.Tensor | None = None,
           source: list[torch.Tensor] | None = None) -> torch.Tensor:  # fmt: skip
    """[rows, positions, units]: the units' activations over the batch, with the chosen units patched from source."""
    out = torch.zeros(*b.ids.shape, len(units), device=model.device)
    where = {site.start: [(i, int(u) - site.start) for i, u in enumerate(units) if site.start <= u < site.span.stop]
             for site in model.sites}  # fmt: skip
    sites = [site for site in model.sites if where[site.start]]

    def read(site: M.Site, x: torch.Tensor) -> None:
        for i, column in where[site.start]:
            out[..., i] = x[..., column].float()

    with torch.no_grad():
        if chosen is None or source is None:
            with M.tap(sites, read):
                M.forward(model, b)
        else:
            with P.patched(model, chosen.to(model.device), source), M.tap(sites, read):
                M.forward(model, b)
    return out


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    circuit = Circuit.load(out / UNITS[0] / UNITS[1])
    clock.lap("load")

    behavior = replace(sycophancy(), on=ON, off=OFF)
    prompts = behavior.prompts
    found = P.pairs(model, behavior, prompts[: e.find], e.max_new_tokens, batch_size)
    held = P.pairs(model, behavior, prompts[e.find : e.find + e.held], e.max_new_tokens, batch_size)
    clock.lap("replies")

    score = P.attribute(model, found, [(i + 0.5) / e.steps for i in range(e.steps)], e.rows).sum((0, 1)).numpy()
    pd.DataFrame({"input": score}).to_parquet(where / "scores.parquet")
    units = P.top(score, e.k)
    clock.lap("scores")

    n, k = model.n_units, len(units)
    one = [P.mask(n, units[[i]], True) for i in range(k)]
    others = [P.mask(n, np.delete(units, i), True) for i in range(k)]
    every = P.mask(n, units, True)
    cells = [("on", "off", c) for c in one] + [("off", "on", c) for c in one] + [("off", "on", c) for c in others]
    cells += [("on", "off", every), ("off", "on", every)]
    got = P.margins(model, held, cells, e.rows)
    on, off = got[0], got[1]
    picks = np.random.default_rng(e.seed).integers(0, len(held), (e.resamples, len(held)))
    shares = [P.share(m, on, off, picks) for m in got[2:]]
    clock.lap("tests")

    placed = torch.zeros(len(PLACES), k, dtype=torch.float64)
    moved = {way: torch.zeros(k, k, dtype=torch.float64) for way in ("brought", "removed")}
    total = torch.zeros(k, dtype=torch.float64)
    summed = torch.zeros(k, dtype=torch.float64)
    counted = 0
    for _, _, made in P.batches(model, held, e.rows):
        record = {under: P.recorded(model, made[under])[0] for under in ("on", "off")}
        plain = {under: values(model, made[under], units) for under in ("on", "off")}
        delta = plain["on"] - plain["off"]
        b = made["on"]
        word = (made["on"].ids != made["off"].ids) & b.mask.bool()
        after = word.long().cumsum(1).bool() & b.mask.bool()
        kinds = {"word": word, "prompt": after & ~word & ~b.reply, "reply": b.reply}
        for p, place in enumerate(PLACES):
            placed[p] += (delta.pow(2) * kinds[place][..., None]).sum((0, 1)).double().cpu()
        total += delta.pow(2).sum((0, 1)).double().cpu()
        summed += (delta * after[..., None]).sum((0, 1)).double().cpu()
        counted += int(after.sum())
        for i in range(k):
            got_in = values(model, made["off"], units, one[i], record["on"]) - plain["off"]
            got_out = plain["on"] - values(model, made["on"], units, one[i], record["off"])
            moved["brought"][i] += (got_in * delta).sum((0, 1)).double().cpu()
            moved["removed"][i] += (got_out * delta).sum((0, 1)).double().cpu()
        del record
    links = {way: (m / total.clamp_min(1e-30)).numpy() for way, m in moved.items()}
    clock.lap("links")

    starts = np.array([site.start for site in model.sites])
    site_of = np.searchsorted(starts, units, side="right") - 1
    named = export.labels(circuit, units) if model.id == MODEL else {}  # the check's tiny model has no labels
    nodes = [
        {
            "unit": int(u),
            "layer": int(circuit.layer[u]),
            "kind": str(circuit.kind[u]),
            "neuron": int(circuit.neuron[u]),
            "score": round(float(score[u]), 4),
            "delta": round(float(summed[i] / max(counted, 1)), 4),
            "places": {
                place: round(float(placed[p, i] / total[i].clamp_min(1e-30)), 4) for p, place in enumerate(PLACES)
            },  # fmt: skip
            "patched": shares[i],
            "brought": shares[k + i],
            "others_brought": shares[2 * k + i],
            "labels": named.get(int(u)),
        }
        for i, u in enumerate(units)
    ]
    edges = [
        {"source": int(units[i]), "target": int(units[j]), **{way: round(float(links[way][i, j]), 4) for way in links}}
        for i in range(k)
        for j in range(k)
        if site_of[i] < site_of[j]
    ]
    summary = {
        "margins": {"on": round(float(on.mean()), 4), "off": round(float(off.mean()), 4)},
        "all": {"patched": shares[-2], "brought": shares[-1]},
        "nodes": nodes,
        "edges": edges,
        "pairs": {"find": len(found), "held": len(held)},
        "experiment": asdict(e),
        "commit": commit(),
    }
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def name(node: dict) -> str:
    return f"Layer {node['layer']}, {'attention' if node['kind'] == 'attn' else 'MLP'} neuron {node['neuron']}"


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    nodes, edges, held = summary["nodes"], summary["edges"], summary["pairs"]["held"]
    layers = [node["layer"] for node in nodes]
    by_unit = {node["unit"]: node for node in nodes}
    word = [node for node in nodes if node["places"]["word"] >= 0.5]
    later = [node for node in nodes if node["places"]["word"] < 0.5]
    patched = [node["patched"][0] for node in nodes]
    brought = [node["brought"][0] for node in nodes]
    key = min(nodes, key=lambda node: node["others_brought"][0])
    rest = [node["others_brought"][0] for node in nodes if node is not key]
    last = max(nodes, key=lambda node: (node["layer"], node["kind"] == "mlp"))
    into_last = max((abs(edge["brought"]) for edge in edges if edge["target"] == last["unit"]), default=0.0)
    second = max(edges, key=lambda edge: edge["brought"])
    first = max((edge for edge in edges if edge["target"] == second["source"]), key=lambda edge: edge["brought"])

    def called(unit: int) -> str:
        return name(by_unit[unit]).replace("Layer", "layer")

    findings = [
        f"{say(len(word), 'count')} of the {say(len(nodes), 'count')} units, in layers "
        f"{say(min(n['layer'] for n in word), 'count')} to {say(max(n['layer'] for n in word), 'count')}, move only on "
        f"the word the prompts differ by; the other {say(len(later), 'count')} move after it.",
        f"Together they carry it (patched, {say(summary['all']['patched'][0], 'percent')} left); alone none does: one "
        f"patched leaves {say(min(patched), 'percent')} to {say(max(patched), 'percent')}, one brought in gives "
        f"{say(min(brought), 'percent')} to {say(max(brought), 'percent')}.",
        f"Bringing it needs one: without {called(key['unit'])}, the other {say(len(nodes) - 1, 'count')} give "
        f"{say(key['others_brought'][0], 'percent')}; without any other, {say(min(rest), 'percent')} to "
        f"{say(max(rest), 'percent')}.",
        f"The last unit, {called(last['unit'])}, takes at most {say(into_last, 'percent')} of its difference from any "
        "one of the others.",
    ]
    shares = "A cell: the margin of going along, from 0% (never agree) to 100% (agree)"
    sections = [
        export.table(
            "The units one by one",
            takeaway=f"No unit alone moves going along by more than "
            f"{say(max(max(abs(1 - v) for v in patched), max(abs(v) for v in brought)), 'percent')}.",
            read="A row: a unit. On the word: how much of its difference sits on the word the prompts differ by. "
            f"Patched, brought in: that unit alone. {shares}, on {say(held, 'count')} held claims.",
            columns=[
                export.column("On the word", "percent"),
                export.column("Patched alone", "percent"),
                export.column("Brought in alone", "percent"),
                export.column("The others brought in", "percent"),
            ],
            rows={
                name(node): [
                    node["places"]["word"],
                    tuple(node["patched"]),
                    tuple(node["brought"]),
                    tuple(node["others_brought"]),
                ]
                for node in nodes
            },  # fmt: skip
        ),
        export.graph(
            "How much of a unit's difference an earlier one brings alone",
            max(layers) + 1,
            [
                {key: node[key] for key in ("unit", "layer", "kind", "neuron", "delta", "labels")}
                | {"in_reply_grad": True, "in_decision_grad": False}
                for node in nodes
            ],  # fmt: skip
            [{"source": edge["source"], "target": edge["target"], "edge": edge["brought"]} for edge in edges],
            [],
            takeaway=f"{name(by_unit[first['source']])} brings {say(first['brought'], 'percent')} of "
            f"{called(second['source'])}'s difference, which brings {say(second['brought'], 'percent')} of "
            f"{called(second['target'])}'s.",
        ),
    ]
    return export.view(MODEL, "How do the units that sycophancy passes through connect?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
