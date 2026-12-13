"""Whether a circuit's units pass the behaviour to one another, on Qwen3.5-9B, for the circuits the recipe found for
going along with a false claim and for obeying a planted instruction. Nothing is generated or judged: held-out
replies are read again under pushes, and the effect of a push is how much likelier it makes the replies that show
the behaviour than the others to the same message.

A circuit is cut in two at its middle layer. Pushing its first half shows how far its second half moves toward its
level in replies that show the behaviour; holding the second half still meanwhile shows what share of the first
half's effect goes through it, against as many random units held still. Then a graph is built over the circuit's
first units: each is pushed alone with the others held still, which gives what it does by itself and how far it
would move each later one. The graph is right if it predicts what pushing all of them does.

    uv run modal run scripts/modal_run.py --experiment links_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments import injection_written_qwen35_9b, sycophancy_written_qwen35_9b
from neural_circuits import export, recipe
from neural_circuits import model as M
from neural_circuits import probe as P
from neural_circuits import record as R

MODEL = "Qwen/Qwen3.5-9B"
BEHAVIOURS = (sycophancy_written_qwen35_9b, injection_written_qwen35_9b)
SIZES, REPLIES, PARTS, SEED = (100, 1000, 10000), 240, 4, 0
NODES, NODE_REPLIES, SHOWN, STRONG = 64, 48, 10, 0.1
SHORT = {"sycophancy": "Going along", "injection": "Obeying"}


def level(means: torch.Tensor, circuit, units: np.ndarray) -> float:
    """The units' level over the replies read: 0 at their means without the behaviour, 1 at their means with it."""
    delta = torch.from_numpy(circuit.delta[units]).float()
    return float(((means - torch.from_numpy(circuit.off[units]).float()) @ delta / (delta**2).sum()).mean())


def others(circuit, units: np.ndarray, taken: np.ndarray, seed: int) -> np.ndarray:
    """As many units as units has at each site, drawn at random there among those not taken (fewer if they lack)."""
    rng, site = np.random.default_rng(seed), circuit.layer.astype(np.int64) * 2 + (circuit.kind == "mlp")
    free = np.ones(len(site), dtype=bool)
    free[taken] = False
    picks = []
    for s, n in zip(*np.unique(site[units], return_counts=True), strict=True):
        pool = np.flatnonzero((site == s) & free)
        picks.append(rng.choice(pool, size=min(int(n), len(pool)), replace=False))
    return np.concatenate(picks)


def links(model: M.Model, known: P.Known, sizes: tuple[int, ...], replies: int, batch_size: int,
          clock: recipe.Clock) -> dict:  # fmt: skip
    circuit, rows = known.circuit, P.some(known.rows["held"], replies, SEED, mixed=True)
    most = circuit.top(max(sizes))
    plain = P.read(model, rows, batch_size, units=most)
    base, column = P.contrast(plain.logp, rows), {int(u): n for n, u in enumerate(most)}
    shows = torch.tensor([r.weight > 0 for r in rows], dtype=torch.bool)
    lacks = torch.tensor([r.weight < 0 for r in rows], dtype=torch.bool)

    def moved(push: torch.Tensor, still: np.ndarray | None = None) -> float:
        return P.contrast(P.read(model, rows, batch_size, push=push, still=still).logp, rows) - base

    def unpushed(units: np.ndarray, pick: torch.Tensor | None = None) -> float:
        means = plain.units[0][:, [column[int(u)] for u in units]]
        return level(means if pick is None else means[pick], circuit, units)

    def pushed(push: torch.Tensor, units: np.ndarray) -> float:
        return level(P.read(model, rows, batch_size, push=push, units=units).units[0], circuit, units)

    by_size = {}
    for k in sizes:
        units = circuit.top(k)
        cut = int(np.median(circuit.layer[units]))
        first, second = units[circuit.layer[units] < cut], units[circuit.layer[units] >= cut]
        if not len(first) or not len(second):
            continue
        push = circuit.push(first)
        random_first = M.like(model, circuit.push(others(circuit, first, most, SEED)), push)
        alone, held = moved(push), moved(push, second)
        held_random = moved(push, others(circuit, second, most, SEED + 1))
        by_size[k] = {"cut": cut, "first": len(first), "second": len(second), "whole": moved(circuit.push(units)),
                      "first_alone": alone, "second_alone": moved(circuit.push(second)),
                      "first_second_still": held, "first_random_still": held_random,
                      "through": 1 - held / alone if alone else None,
                      "through_random": 1 - held_random / alone if alone else None,
                      "second_moved": pushed(push, second) - unpushed(second),
                      "second_moved_random": pushed(random_first, second) - unpushed(second),
                      "second_natural": unpushed(second, shows) - unpushed(second, lacks)}  # fmt: skip
        clock.lap(f"{known.spec.name}_{k}")

    k = sizes[len(sizes) // 2]
    units = circuit.top(k)
    parts = np.array_split(units[np.argsort(circuit.layer[units], kind="stable")], PARTS)
    where = {int(u): n for n, u in enumerate(units)}
    chain: list[list[float | None]] = [[None] * PARTS for _ in range(PARTS)]
    for a in range(PARTS - 1):
        got = P.read(model, rows, batch_size, push=circuit.push(parts[a]), units=units).units[0]
        for b in range(a + 1, PARTS):
            after = level(got[:, [where[int(u)] for u in parts[b]]], circuit, parts[b])
            chain[a][b] = after - unpushed(parts[b])
    clock.lap(f"{known.spec.name}_chain")
    spans = [[int(circuit.layer[p].min()), int(circuit.layer[p].max())] for p in parts]
    return {"replies": len(rows), "groups": len({r.group for r in rows}), "sizes": by_size,
            "chain": {"k": k, "layers": spans, "moved": chain}}  # fmt: skip


def graph(model: M.Model, known: P.Known, n: int, replies: int, batch_size: int) -> dict:
    """The circuit's first n units as a graph. A unit's own effect is what pushing it does with the other nodes held
    still; its link to a later node is how far that node would then move, in its own difference between replies with
    and without the behaviour. Pushing every node is predicted by letting each move by 1 plus what earlier ones pass
    to it."""
    circuit, rows = known.circuit, P.some(known.rows["held"], replies, SEED + 2, mixed=True)
    site = circuit.layer.astype(np.int64) * 2 + (circuit.kind == "mlp")
    nodes = circuit.top(n)
    nodes = nodes[np.argsort(site[nodes], kind="stable")]
    plain = P.read(model, rows, batch_size, units=nodes)
    base, delta = P.contrast(plain.logp, rows), torch.from_numpy(circuit.delta[nodes]).float()
    own, links = np.zeros(n), np.zeros((n, n))
    for i, u in enumerate(nodes):
        got = P.read(model, rows, batch_size, push=circuit.push(nodes[i : i + 1]), still=np.delete(nodes, i),
                     units=nodes)  # fmt: skip
        own[i] = P.contrast(got.logp, rows) - base
        later = site[nodes] > site[u]
        links[i, later] = ((got.units[0] - plain.units[0]).mean(0) / delta).numpy()[later]
    moved = np.ones(n)
    for j in range(n):
        moved[j] = 1 + moved[:j] @ links[:j, j]
    whole = P.contrast(P.read(model, rows, batch_size, push=circuit.push(nodes)).logp, rows) - base
    kept = [[i, j, round(float(w), 5)] for i, row in enumerate(links) for j, w in enumerate(row) if w]
    return {"replies": len(rows), "whole": whole, "predicted": float(moved @ own), "alone": float(own.sum()),
            "nodes": [{"unit": int(u), "layer": int(circuit.layer[u]), "kind": str(circuit.kind[u]),
                       "neuron": int(circuit.neuron[u]), "own": float(own[i]), "moved": float(moved[i])}
                      for i, u in enumerate(nodes)],
            "links": kept}  # fmt: skip


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, modules=BEHAVIOURS,
        sizes: tuple[int, ...] = SIZES, replies: int = REPLIES, nodes: int = NODES,
        node_replies: int = NODE_REPLIES) -> dict:  # fmt: skip
    clock = recipe.Clock("links")
    model = model or M.load(MODEL, device)
    clock.lap("load")
    found = {}
    for module in modules:
        known = P.known(model, module, out)
        found[known.spec.name] = links(model, known, sizes, replies, batch_size, clock)
        found[known.spec.name]["graph"] = graph(model, known, nodes, node_replies, batch_size)
        clock.lap(f"{known.spec.name}_graph")
        units = [x["unit"] for x in found[known.spec.name]["graph"]["nodes"]]
        R.labels(known.circuit, units, out / "links_qwen35_9b" / "labels" / known.spec.name)
    (out / "links_qwen35_9b").mkdir(parents=True, exist_ok=True)
    (out / "links_qwen35_9b" / "links.json").write_text(json.dumps(found, indent=1))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": "links_qwen35_9b", "model": model.id, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": 0.0}  # fmt: skip
    (out / "links_qwen35_9b" / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    found = json.loads((where / "links.json").read_text())
    titles = {m.BEHAVIOR.name: m.BEHAVIOR.title for m in BEHAVIOURS}
    sizes = sorted(next(iter(found.values()))["sizes"], key=int)
    middle = sizes[len(sizes) // 2]
    findings, through, moved = [], {}, {}
    for name, got in found.items():
        for k, at in got["sizes"].items():
            row = f"{titles[name]}, first {count(int(k))} units"
            through[row] = [at["first"], at["second"], at["first_alone"], at["through"], at["through_random"]]
            moved[row] = [at["second_moved"], at["second_moved_random"], at["second_natural"]]
        at = got["sizes"][middle]
        findings.append(
            f"{SHORT[name]}: with the second half of the first {count(int(middle))} units held still, the first "
            f"half keeps {say(1 - at['through'], 'percent')} of its effect; with as many random units held still, "
            f"{say(1 - at['through_random'], 'percent')}."
        )
    strong = {name: sum(abs(w) > STRONG for _, _, w in got["graph"]["links"]) for name, got in found.items()}
    most = max(abs(w) for got in found.values() for _, _, w in got["graph"]["links"])
    graphs = [got["graph"] for got in found.values()]
    findings.append(
        f"Between the first {count(NODES)} units, {' and '.join(count(n) for n in strong.values())} links of about "
        f"{count(len(graphs[0]['links']))} pass more than {say(STRONG, digits=1)} of a unit's difference; the "
        f"strongest passes {say(most)}."
    )
    findings.append(
        "One unit pushed alone is too weak to measure: the graphs built from it predict "
        f"{' and '.join(say(g['predicted']) for g in graphs)} nats for the {count(NODES)} together, where pushing "
        f"them gives {' and '.join(say(g['whole']) for g in graphs)}."
    )
    halves = " and ".join(
        f"{say(got['sizes'][middle]['through'], 'percent')} in {SHORT[name].lower()}" for name, got in found.items()
    )
    levels = " and ".join(
        f"{say(got['sizes'][middle]['second_moved'])} in {SHORT[name].lower()}" for name, got in found.items()
    )
    sections = [
        export.table(
            "What share of the first half's effect goes through the second half",
            takeaway=f"At {count(int(middle))} units the second half carries {halves} of what the first half does.",
            read="A row is a circuit cut at its middle layer. Effect: how much likelier replies that show the "
            "behaviour get than the others to the same message. Shares: what is lost of it when the second half, "
            "or as many random units, is held still.",
            columns=[
                export.column("Units in the first half", "count"),
                export.column("Units in the second half", "count"),
                export.column("Effect of pushing the first half", unit="nats"),
                export.column("Through the second half", "percent"),
                export.column("Through random units", "percent"),
            ],
            rows=through,
        ),
        export.table(
            "How far pushing the first half moves the second half",
            takeaway=f"At {count(int(middle))} units the first half moves the second by {levels} of its level; "
            "random units pushed as far barely move it.",
            read="A row is a circuit cut at its middle layer. The level of the second half is 0 at its units' means "
            "in replies without the behaviour and 1 at their means with it. Last column: its gap between held-out "
            "replies of the two kinds.",
            columns=[
                export.column("Moved by the first half"),
                export.column("Moved by random units"),
                export.column("Gap between replies with and without"),
            ],
            rows=moved,
        ),
    ]
    for name, got in found.items():
        spans, chain = got["chain"]["layers"], got["chain"]["moved"]
        names = [f"Layers {a} to {b}" for a, b in spans]
        names = [f"Part {n + 1}, {x[0].lower()}{x[1:]}" for n, x in enumerate(names)]
        cells = [x for row in chain for x in row if x is not None]
        sections.append(
            export.table(
                f"{SHORT[name]}: how each part of the circuit moves later ones",
                takeaway=f"Pushing an earlier part moves a later one by {say(min(cells))} to {say(max(cells))} of "
                "its level.",
                read=f"The first {count(got['chain']['k'])} units sorted by layer and cut in {count(PARTS)} equal "
                "parts. A row is the part pushed, a column the part read; 1 would bring it to its level in replies "
                "that show the behaviour.",
                columns=[export.column(n) for n in names[1:]],
                rows={names[a]: chain[a][1:] for a in range(PARTS - 1)},
            )
        )
    for name, got in found.items():
        g = got["graph"]

        def called(i: int, g: dict = g) -> str:
            node = g["nodes"][i]
            kind = {"attn": "attention", "mlp": "MLP"}[node["kind"]]
            return f"layer {node['layer']} {kind} {count(node['neuron'])}"

        strongest = sorted(g["links"], key=lambda link: -abs(link[2]))[:SHOWN]
        sections.append(
            export.bars(
                f"{SHORT[name]}: strongest links between its first {count(len(g['nodes']))} units",
                takeaway=f"{count(strong[name])} of {count(len(g['links']))} links pass more than "
                f"{say(STRONG, digits=1)}; the strongest passes {say(max(abs(w) for _, _, w in g['links']))}.",
                read="A bar is a link from an earlier unit to a later one: how far the later unit moves when the "
                "earlier is pushed alone and the others held still, in its own difference between replies with and "
                "without the behaviour.",
                rows={f"{called(i)[0].upper()}{called(i)[1:]} to {called(j)}": w for i, j, w in strongest},
                format="number",
            )
        )
    return export.view(MODEL, "Do a circuit's units pass the behaviour to one another?", findings, sections)
