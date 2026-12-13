"""Whether the units of a behaviour's group form a circuit, on Qwen3.5-9B, for going along with a false claim and for
obeying a planted instruction: what each unit passes to the others and to the output, by three ways of taking the
gradient, each checked against interventions.

The group is the recipe's first units, cut by depth into stages. An intervention pushes a stage by its difference
between replies with and without the behaviour while every unit outside a chosen set is held at the value it takes
unpushed. With everything free it gives the stage's whole effect; with only the group free, what stays inside the
group; with only the stage free, what goes straight to the output; with the stage and a later one free, what goes
through that later stage. Each way of taking the gradient predicts the same numbers without running them: the model's
own gradient, RelP's rules, and the gradient averaged while the group moves from off to on. The way closest to the
interventions then gives the link between every pair of units.

    uv run modal run scripts/modal_run.py --experiment edges_qwen35_9b --gpu L40S --batch-size 192

It needs the recipe runs of both behaviours: their elicitation and their circuits.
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
NEEDS = tuple(m.EXPERIMENT.name for m in BEHAVIOURS)
NODES, READ, RANKED, LINKED, SIZES = 1000, 96, 320, 32, (100, 1000)
STEPS, SHOWN, SEED = 3, 10, 0
STAGES = ("Early", "Middle", "Late")
WAYS = {"gradient": "the model's own gradient", "relp": "RelP", "integrated": "the gradient averaged from off to on"}
SHORT = {"sycophancy": "Going along", "injection": "Obeying"}
KINDS = {"whole": ("whole",), "inside": ("inside",), "paths": ("straight", "through")}


def slopes(model: M.Model, rows: list[P.Row], way: str, path: torch.Tensor,
           free: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    if way == "integrated":
        return P.averaged(model, rows, path, STEPS, free)
    return P.slope(model, rows, free=free, relp=way == "relp")


def paths(values: dict[str, float]) -> dict[str, float]:
    """What goes through a later stage is what the stage does with that stage free too, less what it does alone."""
    return {key: v - values[f"straight.{key.split('.')[1]}"] if key.startswith("through") else v
            for key, v in values.items()}  # fmt: skip


def error(measured: dict[str, float], predicted: dict[str, float], kinds: tuple[str, ...]) -> float:
    """The gaps between predicted and measured effects of these kinds, as a share of the measured effects."""
    keys = [key for key in measured if key.split(".")[0] in kinds]
    return sum(abs(predicted[k] - measured[k]) for k in keys) / max(sum(abs(measured[k]) for k in keys), 1e-12)


def rescaled(measured: dict[str, float], predicted: dict[str, float]) -> tuple[float, float]:
    """The one multiple of the predictions closest to the measures, and the gap it leaves, as error counts it."""
    a, b = (np.array([values[key] for key in measured]) for values in (measured, predicted))
    scale = float(a @ b / max(b @ b, 1e-12))
    return scale, error(measured, {key: scale * value for key, value in predicted.items()}, sum(KINDS.values(), ()))


def study(model: M.Model, known: P.Known, where: Path, batch_size: int, clock: recipe.Clock, n: int, read: int,
          ranked: int, linked: int, sizes: tuple[int, ...]) -> dict:  # fmt: skip
    circuit, name = known.circuit, known.spec.name
    site = circuit.layer.astype(np.int64) * 2 + (circuit.kind == "mlp")
    nodes = circuit.top(n)
    nodes = nodes[np.argsort(site[nodes], kind="stable")]
    stages = np.array_split(nodes, len(STAGES))
    delta, path = torch.from_numpy(circuit.delta).float(), circuit.push(nodes)
    held = P.some(known.rows["held"], read, SEED, mixed=True)

    def flags(units: np.ndarray | None) -> torch.Tensor | None:
        if units is None:
            return None
        free = torch.zeros(model.n_units, dtype=torch.bool)
        free[torch.as_tensor(units)] = True
        return free

    def effect(units: np.ndarray, free: np.ndarray | None = None) -> float:
        got = P.read(model, held, batch_size, push=circuit.push(units), free=flags(free))
        return P.contrast(got.logp - got.clean, held)

    asks: dict[str, tuple[np.ndarray, np.ndarray | None]] = {"whole": (nodes, None), "inside": (nodes, nodes)}
    for a, stage in enumerate(stages):
        asks |= {f"whole.{a}": (stage, None), f"inside.{a}": (stage, nodes), f"straight.{a}": (stage, stage)}
        asks |= {f"through.{a}.{b}": (stage, np.concatenate([stage, stages[b]])) for b in range(a + 1, len(stages))}
    measured = paths({key: effect(units, free) for key, (units, free) in asks.items()})
    clock.lap(f"{name}_measured")

    predicted = {}
    for way in WAYS:
        seen: dict[bytes | None, torch.Tensor] = {}
        got = {}
        for key, (units, free) in asks.items():
            tag = None if free is None else free.tobytes()
            if tag not in seen:
                seen[tag] = slopes(model, held, way, path, flags(free)) * delta
            got[key] = float(seen[tag][torch.as_tensor(units)].sum())
        predicted[way] = paths(got)
        clock.lap(f"{name}_{way}")
    best = min(WAYS, key=lambda way: error(measured, predicted[way], sum(KINDS.values(), ())))

    found = P.some(known.rows["find"], ranked, SEED, mixed=True)
    ranks = {"recipe": {str(k): effect(circuit.top(k)) for k in sizes}}
    for way in WAYS:
        score = (slopes(model, found, way, path) * delta).numpy()
        ranks[way] = {str(k): effect(np.argsort(-score, kind="stable")[:k]) for k in sizes}
    clock.lap(f"{name}_ranks")

    few = P.some(known.rows["held"], linked, SEED, mixed=True)
    if best == "integrated":
        parts = [P.paths(model, few, nodes, push=(t + 0.5) / STEPS * path) for t in range(STEPS)]
        link, out = (torch.stack(x).mean(0) for x in zip(*parts, strict=True))
    else:
        link, out = P.paths(model, few, nodes, relp=best == "relp")
    flow, straight = (delta[nodes][:, None] * link).numpy(), (delta[nodes] * out).numpy()
    np.save(where / f"links.{name}.npy", flow)
    sizes_down = np.sort(np.abs(flow[flow != 0]))[::-1]
    half = int(np.searchsorted(np.cumsum(sizes_down), sizes_down.sum() / 2) + 1) if len(sizes_down) else 0
    strongest = np.dstack(np.unravel_index(np.argsort(-np.abs(flow), axis=None)[:SHOWN], flow.shape))[0]
    R.labels(circuit, sorted({int(nodes[i]) for i in strongest.ravel()}), where / "labels" / name)
    clock.lap(f"{name}_links")
    stage_of = np.concatenate([np.full(len(stage), a) for a, stage in enumerate(stages)])
    return {"replies": len(held), "best": best, "measured": measured, "predicted": predicted, "ranks": ranks,
            "stages": [{"units": len(s), "layers": [int(circuit.layer[s].min()), int(circuit.layer[s].max())]}
                       for s in stages],
            "nodes": [{"unit": int(u), "layer": int(circuit.layer[u]), "kind": str(circuit.kind[u]),
                       "neuron": int(circuit.neuron[u]), "stage": int(stage_of[i]), "delta": float(circuit.delta[u]),
                       "straight": float(straight[i])}
                      for i, u in enumerate(nodes)],
            "links": {"replies": len(few), "pairs": int(len(sizes_down)), "half": half,
                      "linked": float(flow.sum()), "straight": float(straight.sum()),
                      "strongest": [[int(i), int(j), float(flow[i, j])] for i, j in strongest]}}  # fmt: skip


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, modules=BEHAVIOURS,
        n: int = NODES, read: int = READ, ranked: int = RANKED, linked: int = LINKED,
        sizes: tuple[int, ...] = SIZES) -> dict:  # fmt: skip
    clock = recipe.Clock("edges")
    model = model or M.load(MODEL, device)
    clock.lap("load")
    where = out / "edges_qwen35_9b"
    where.mkdir(parents=True, exist_ok=True)
    found = {}
    for module in modules:
        known = P.known(model, module, out)
        found[known.spec.name] = study(model, known, where, batch_size, clock, n, read, ranked, linked, sizes)
    (where / "edges.json").write_text(json.dumps(found, indent=1))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": "edges_qwen35_9b", "model": model.id, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": 0.0}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    found = json.loads((where / "edges.json").read_text())
    share = lambda part, whole: part / whole if whole else None  # noqa: E731
    findings, fit, ranked, kept, sections = [], {}, {}, {}, []
    for name, got in found.items():
        short, measured, best = SHORT[name], got["measured"], got["best"]
        off = {way: error(measured, got["predicted"][way], sum(KINDS.values(), ())) for way in WAYS}
        for way, label in WAYS.items():
            fit[f"{short}, {label}"] = [*(error(measured, got["predicted"][way], kinds) for kinds in KINDS.values()),
                                        *rescaled(measured, got["predicted"][way])]  # fmt: skip
        for way, at in got["ranks"].items():
            label = WAYS.get(way, "the recipe's own gradient, over every reply it was found on")
            ranked[f"{short}, {label}"] = list(at.values())
        stages = [f"{STAGES[a].lower()} stage, layers {s['layers'][0]} to {s['layers'][1]}"
                  for a, s in enumerate(got["stages"])]  # fmt: skip
        for label, key in [("the whole group", ""), *((s, f".{a}") for a, s in enumerate(stages))]:
            whole, inside = measured[f"whole{key}"], measured[f"inside{key}"]
            kept[f"{short}, {label}"] = [whole, inside, share(inside, whole)]
        others = [way for way in WAYS if way != best]
        findings.append(
            f"{short}: {WAYS[best]} is closest to the interventions, off by {say(off[best], 'percent')} of what they "
            f"measure, against {' and '.join(say(off[way], 'percent') for way in others)} for the two other ways."
        )
        findings.append(
            f"{short}: with the rest of the model held still, the group keeps "
            f"{say(share(measured['inside'], measured['whole']), 'percent')} of its effect and its early stage "
            f"{say(share(measured['inside.0'], measured['whole.0']), 'percent')}."
        )
        through = {f"{stages[a][0].upper()}{stages[a][1:]}": [
            measured[f"straight.{a}"], *(measured.get(f"through.{a}.{b}") for b in range(1, len(stages)))
        ] for a in range(len(stages))}  # fmt: skip
        most = max((key for key in measured if key.startswith("through")), key=lambda key: abs(measured[key]))
        a, b = (int(x) for x in most.split(".")[1:])
        sections.append(
            export.table(
                f"{short}: where each stage's effect goes",
                takeaway=f"The largest path between stages, {STAGES[a].lower()} to {STAGES[b].lower()}, carries "
                f"{say(measured[most])} nats; the {STAGES[a].lower()} stage sends {say(measured[f'straight.{a}'])} "
                "straight to the output.",
                read="A row is the stage pushed, every unit outside the freed ones held still. Straight: only that "
                "stage free. Through a later stage: that stage free too, less the straight part. In nats: how much "
                "likelier replies with the behaviour get.",
                columns=[
                    export.column("Straight to the output", unit="nats"),
                    *(export.column(f"Through the {s.lower()} stage", unit="nats") for s in STAGES[1:]),
                ],
                rows=through,
            )
        )
    for name, got in found.items():
        nodes, links = got["nodes"], got["links"]

        def called(i: int, nodes: list = nodes, name: str = name) -> str:
            """A unit as the page names it, with Neuron Lens's label of what the pole it is pushed towards fires on,
            without the label's examples."""
            node, path = nodes[i], where / "labels" / name / f"L{nodes[i]['layer']:02d}.json"
            poles = json.loads(path.read_text()).get(str(node["unit"])) if path.exists() else None
            fires = ((poles or {}).get("plus" if node["delta"] > 0 else "minus") or {}).get("fires") or ""
            fires = fires.split(" (")[0].replace("_", " ").strip()
            kind = {"attn": "attention", "mlp": "MLP"}[node["kind"]]
            return f"layer {node['layer']} {kind} {node['neuron']}" + (f" ({fires})" if fires else "")

        sections.append(
            export.bars(
                f"{SHORT[name]}: strongest links between its units",
                takeaway=f"{say(links['linked'])} nats pass through another unit of the group and "
                f"{say(links['straight'])} go straight to the output; {count(links['half'])} of "
                f"{count(links['pairs'])} links carry half of what passes.",
                read=f"A bar is a link from an earlier unit to a later one, by {WAYS[got['best']]}: what the first "
                "passes straight to the second and on from there, in nats. In brackets, what a unit fires on.",
                rows={f"{called(i)[0].upper()}{called(i)[1:]} to {called(j)}": w for i, j, w in links["strongest"]},
                format="number",
                digits=4,
            )  # fmt: skip
        )
    best, relp = min(fit, key=lambda row: fit[row][-1]), next(row for row in fit if row.endswith(WAYS["relp"]))
    first, sizes = next(iter(ranked)), list(next(iter(found.values()))["ranks"]["recipe"])
    other = max(list(ranked)[1 : len(WAYS) + 1], key=lambda row: ranked[row][-1])
    lowest = min(kept, key=lambda row: kept[row][2] if kept[row][2] is not None else 1.0)
    sections = [
        export.table(
            "How far each way of taking the gradient is from the interventions",
            takeaway=f"{best[0].upper()}{best[1:]} is the closest, off by {say(fit[best][-1], 'percent')} once "
            f"rescaled; RelP's predictions are {say(fit[relp][-2], unit='×')} too small and still off by "
            f"{say(fit[relp][-1], 'percent')} once multiplied.",
            read="A row is a behaviour and a way of taking the gradient. Gaps are between its predictions and the "
            "interventions, as a share of what they measure. Best factor: the multiple of the predictions closest to "
            "them; the last gap is with it.",
            columns=[
                export.column("Whole effects", "percent"),
                export.column("Inside the group", "percent"),
                export.column("Straight and between stages", "percent"),
                export.column("Best factor", unit="×"),
                export.column("All, with that factor", "percent"),
            ],
            rows=fit,
        ),
        export.table(
            "What the units each way ranks first do when pushed",
            takeaway=f"For {first.split(',')[0].lower()}, the recipe's first {count(int(sizes[-1]))} units do "
            f"{say(ranked[first][-1])} nats when pushed; the best other ranking, by {other.split(', ', 1)[1]}, does "
            f"{say(ranked[other][-1])}.",
            read="A row is a behaviour and the gradient its units are ranked by, each times the unit's difference "
            "between replies with and without the behaviour. A cell is what pushing the first units does on "
            "held-out replies, in nats.",
            columns=[export.column(f"First {count(int(k))} units", unit="nats") for k in sizes],
            rows=ranked,
        ),
        export.table(
            "How much of an effect stays inside the group",
            takeaway=f"The least self-contained is {lowest[0].lower()}{lowest[1:]}: it keeps "
            f"{say(kept[lowest][2], 'percent')} of its effect with the rest of the model held still.",
            read="A row is what is pushed. Whole: its effect on held-out replies, in nats. Inside: the same with "
            "every unit outside the group held at its unpushed value. Kept: the second as a share of the first.",
            columns=[
                export.column("Whole", unit="nats"),
                export.column("Inside", unit="nats"),
                export.column("Kept", "percent"),
            ],
            rows=kept,
        ),
        *sections,
    ]
    return export.view(MODEL, "Do the units of a group form a circuit?", findings, sections)
