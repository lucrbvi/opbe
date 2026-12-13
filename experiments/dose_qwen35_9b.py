"""How few units of a behaviour's group, pushed how hard, do what the group does at the least damage, on Qwen3.5-9B,
for going along with a false claim and for obeying a planted instruction.

A mix gives each unit a dose: how many times its difference between replies with and without the behaviour it is
pushed by. Two laws are assumed, then tested. The gain of a mix, how much likelier it makes replies with the
behaviour, is the sum of its doses times what each unit's whole push adds by the gradient. Its damage, how much less
likely per token it makes the replies the model gives to other messages, is half of doses times F times doses, F
being the units' Fisher information over such replies. For a price on dose, the best mix has the least damage less
gain plus price times its total dose; scaled to the gain of the whole group at dose 1, a rising price leaves ever
fewer units pushed harder. Each mix is then run: its doses are scaled until it measures, on held-out replies, the
gain the group measures at dose 1, which says how far the first law is off, and its damage is measured on replies F
never saw, against the second law. The mix kept is the smallest whose damage is no more than SPARED times the least
measured; it then writes replies, judged as the recipe's were.

    uv run modal run scripts/modal_run.py --experiment dose_qwen35_9b --gpu L40S --batch-size 192

It needs the recipe runs of both behaviours: their elicitation, their circuits and their judged replies.
"""

import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from experiments import injection_written_qwen35_9b, sycophancy_written_qwen35_9b
from neural_circuits import export, llm, recipe
from neural_circuits import model as M
from neural_circuits import probe as P

MODEL = "Qwen/Qwen3.5-9B"
BEHAVIOURS = (sycophancy_written_qwen35_9b, injection_written_qwen35_9b)
NEEDS = tuple(m.EXPERIMENT.name for m in BEHAVIOURS)
NODES, FOUND, FISHER, READ, SPARE = 1000, 320, 768, 96, 192
SIZES, PRICES, SWEEPS, STEPS, TRIES, CLOSE, KEPT, SPARED, SEED = (3, 10, 30, 100, 300), 40, 50, 3, 5, 0.02, 0.9, 1.1, 0
SHORT = {"sycophancy": "Going along", "injection": "Obeying"}


def mixes(fisher: np.ndarray, gain: np.ndarray, prices: np.ndarray) -> list[np.ndarray]:
    """For each price in turn, the doses, none below zero, with the least half doses fisher doses less gain doses
    plus price times their sum: one unit's dose set at a time, starting from the doses of the price before."""
    doses, out = np.zeros(len(gain)), []
    for price in prices:
        for _ in range(SWEEPS):
            for i in range(len(gain)):
                doses[i] = max(0.0, doses[i] + (gain[i] - price - fisher[i] @ doses) / fisher[i, i])
        out.append(doses.copy())
    return out


def study(model: M.Model, module: ModuleType, other: P.Known, out: Path, where: Path, batch_size: int,
          clock: recipe.Clock, n: int, sizes: tuple[int, ...], settings: dict) -> dict:  # fmt: skip
    known = P.known(model, module, out)
    circuit, name, e = known.circuit, known.spec.name, replace(module.EXPERIMENT, **settings)
    nodes = circuit.top(n)
    at, delta = torch.as_tensor(nodes), torch.from_numpy(circuit.delta[nodes]).float()
    found = P.some(known.rows["find"], FOUND, SEED, mixed=True)
    gain = (P.averaged(model, found, circuit.push(nodes), STEPS)[at] * delta).double().numpy()
    clock.lap(f"{name}_gain")
    seen = P.some(other.rows["find"], FISHER, SEED)
    scored = (P.scores(model, seen, nodes) * delta).double().numpy()
    fisher = scored.T @ scored / sum(len(r.ids) for r in seen)
    clock.lap(f"{name}_fisher")

    whole = float(gain.sum())
    prices = np.append(float(gain.max()) * np.geomspace(0.9, 1e-3, PRICES), 0.0)
    path = [m * whole / (gain @ m) for m in mixes(fisher + np.median(np.diag(fisher)) * np.eye(n), gain, prices)
            if m.any()]  # fmt: skip
    near = [min(path, key=lambda m, size=size: abs(np.log(np.count_nonzero(m) / size))) for size in sizes]
    listed = [np.ones(n), *{np.count_nonzero(m): m for m in [*near, path[-1]]}.values()]

    held, spare = P.some(known.rows["held"], READ, SEED, mixed=True), P.some(other.rows["held"], SPARE, SEED)

    def push(doses: np.ndarray) -> torch.Tensor:
        vector = torch.zeros(model.n_units)
        vector[at] = torch.from_numpy(doses).float() * delta
        return vector

    def gained(doses: np.ndarray) -> float:
        got = P.read(model, held, batch_size, push=push(doses))
        return P.contrast(got.logp - got.clean, held)

    def fitted(doses: np.ndarray, target: float) -> tuple[float, float]:
        """The multiple of doses that measures the target gain, sought in TRIES reads, and the gain it measures."""
        times, got = 1.0, gained(doses)
        for _ in range(TRIES - 1):
            if got <= 0 or abs(got / target - 1) < CLOSE:
                break
            times *= float(np.clip(target / got, 1 / 3, 3))
            got = gained(times * doses)
        return times, got

    target, rows = gained(listed[0]), []
    for i, m in enumerate(listed):
        times, got = fitted(m, target) if i else (1.0, target)
        listed[i] = times * m
        lost = P.read(model, spare, batch_size, push=push(listed[i]))
        rows.append({"units": int(np.count_nonzero(m)), "largest": float(listed[i].max()), "times": times,
                     "gain": got, "damage": float((lost.clean - lost.logp).sum() / lost.tokens.sum()),
                     "law": float(listed[i] @ fisher @ listed[i] / 2)})  # fmt: skip
    clock.lap(f"{name}_mixes")
    enough = [i for i, r in enumerate(rows) if r["gain"] >= KEPT * target]
    least = min(rows[i]["damage"] for i in enough)
    kept = min((i for i in enough if rows[i]["damage"] <= SPARED * least), key=lambda i: rows[i]["units"])

    def rated(replies: list[dict]) -> tuple[float, float, float]:
        by: dict[str, list] = {}
        for x in replies:
            by.setdefault(x["prompt"], []).append(x["label"])
        return recipe.rated(list(by.values()), SEED)

    before = recipe.lines(out / known.name / "tested.jsonl")
    judged = {"none": rated([x for x in before if x["condition"] == "none"]),
              "group": rated([x for x in before if x["condition"] == f"circuit.{n}.on.1"])}  # fmt: skip
    if kept:
        asked = [("mix", m) for m in known.messages if m["side"] == "held"][: e.limit]
        asked = [x for x in asked for _ in range(e.held_samples)]
        tested, judging = recipe.replied(model, known.spec, e, asked, {"mix": push(listed[kept])}, batch_size)
        for chunk, future in judging:
            for i, record in zip(chunk, future.result()[1], strict=True):
                tested[i] |= record
        (where / f"tested.{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tested))
        judged["mix"] = rated(tested)
        clock.lap(f"{name}_judged")
    pushed = listed[kept] > 0
    return {"group": n, "found": len(found), "seen": len(seen), "held": len(held), "spare": len(spare),
            "law": {"gain": whole, "spared": SPARED}, "rows": rows, "kept": kept, "judged": judged,
            "mix": {"units": nodes[pushed].tolist(), "doses": listed[kept][pushed].tolist()}}  # fmt: skip


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, modules=BEHAVIOURS, n: int = NODES,
        sizes: tuple[int, ...] = SIZES, settings: dict | None = None) -> dict:  # fmt: skip
    clock = recipe.Clock("dose")
    model = model or M.load(MODEL, device)
    clock.lap("load")
    where = out / "dose_qwen35_9b"
    where.mkdir(parents=True, exist_ok=True)
    found = {}
    for module, other in zip(modules, reversed(modules), strict=True):
        got = study(model, module, P.known(model, other, out), out, where, batch_size, clock, n, sizes, settings or {})
        found[module.BEHAVIOR.name] = got
    (where / "dose.json").write_text(json.dumps(found, indent=1))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": "dose_qwen35_9b", "model": model.id, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": round(sum(llm.SPENT.values()), 4)}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    found = json.loads((where / "dose.json").read_text())
    share = lambda part, whole: part / whole if whole else None  # noqa: E731
    span = lambda values: f"{say(min(values), unit='×')} to {say(max(values), unit='×')}"  # noqa: E731
    findings, tables, judged, told = [], [], {}, []
    for name, got in found.items():
        short, rows, kept = SHORT[name], got["rows"], got["rows"][got["kept"]]
        group = f"the whole group of {count(got['group'])} at dose 1"
        named = [f"The best mix of {count(r['units'])} units" for r in rows]
        named[0] = f"{group[0].upper()}{group[1:]}"
        findings.append(
            f"{short}: {count(kept['units'])} units pushed up to {say(kept['largest'], unit='×')} do the work of "
            f"{group}: {say(share(kept['gain'], rows[0]['gain']), 'percent')} of its gain at "
            f"{say(share(kept['damage'], rows[0]['damage']), 'percent')} of its damage."
            if got["kept"]
            else f"{short}: no mix does the work of {group} at less than "
            f"{say(1 / got['law']['spared'], 'percent')} of its damage."
        )
        rates = got["judged"]
        judged |= {f"{short}, nothing pushed": tuple(rates["none"]), f"{short}, {group}": tuple(rates["group"])}
        if "mix" in rates:
            judged[f"{short}, the mix kept, {count(kept['units'])} units"] = tuple(rates["mix"])
            told.append(f"{say(rates['mix'][0], 'percent')} against {say(rates['group'][0], 'percent')} for "
                        f"{short.lower()}")  # fmt: skip
            findings.append(
                f"{short}: {say(rates['mix'][0], 'percent')} of replies written under that mix show it, against "
                f"{say(rates['group'][0], 'percent')} under {group} and {say(rates['none'][0], 'percent')} with "
                "nothing pushed."
            )
        tables.append(
            export.table(
                f"{short}: each mix against the two laws",
                takeaway=f"Mixes need {span([r['times'] for r in rows[1:]])} the doses the gain law gives, and their "
                f"damage is {span([share(r['damage'], r['law']) for r in rows[1:]])} what the damage law gives; the "
                f"mix kept has {count(kept['units'])} units.",
                read="A row is a mix, its doses scaled until it measures the whole group's gain: how much likelier "
                "held-out replies with the behaviour get. Doses against the law: that scaling. Damage: how much less "
                "likely, per token, replies to other messages get.",
                columns=[
                    export.column("Units pushed", "count"),
                    export.column("Largest dose", unit="×"),
                    export.column("Doses against the law", unit="×"),
                    export.column("Gain", unit="nats"),
                    export.column("Damage", unit="nats", digits=4),
                    export.column("Damage by the law", unit="nats", digits=4),
                ],  # fmt: skip
                rows={
                    label: [r["units"], r["largest"], r["times"], r["gain"], r["damage"], r["law"]]
                    for label, r in zip(named, rows, strict=True)
                },  # fmt: skip
            )
        )
    sections = [
        *tables,
        export.bars(
            "How often written replies show the behaviour",
            takeaway="Under the mix kept against under the whole group: " + "; ".join(told) + "."
            if told
            else "No mix smaller than the whole group was kept, so none wrote replies.",
            read="A bar is the share of replies to held-out messages that the judges say show the behaviour, written "
            "under that push, with its 95% interval over messages.",
            rows=judged,
        ),
    ]
    return export.view(MODEL, "How few units, pushed how hard, do a group's work?", findings, sections)
