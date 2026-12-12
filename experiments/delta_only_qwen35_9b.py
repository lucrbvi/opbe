"""Whether the gradient helps choose a circuit's units, or whether their difference alone chooses as well. The
recipe ranks units by their difference between replies that show the behaviour and replies that do not, times the
gradient of how much likelier the first are. That gradient is the sum, over a reply's tokens, of how a push moves
each sampled token, which averages to zero over the model's own samples: only the part that goes with the behaviour
is signal, and in group_relative_qwen35_9b its size fell as one over the square root of the replies.

On the pairs and on the rare prompts with their starts of group_relative_qwen35_9b, the circuit is measured again
with no system prompt and its first 1,000 units chosen three ways: by the product, as the recipe does; by the size of
the difference alone; and by that size over the unit's deviation on replies without the behaviour. On the held-out
prompts, each choice's difference is pushed on at the strength of the pairs' product circuit, times 1 and 2, beside
random units pushed as far.

    uv run python -m experiments.delta_only_qwen35_9b
    uv run modal run scripts/modal_run.py --experiment delta_only_qwen35_9b --gpu L40S --batch-size 192

The first copies group_relative_qwen35_9b's elicited.json, with no Tinker call, for the second to send to the GPU.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments import group_relative_qwen35_9b as G
from neural_circuits import export, llm, recipe
from neural_circuits import model as M
from neural_circuits import record as R
from neural_circuits.circuit import Circuit, measure

NAME = "delta_only_qwen35_9b"
SOURCE = G
DATA = ("pairs", "starts")
RANKS = ("product", "delta", "standard")
K: int = 1000
DOSES = (1.0, 2.0)
WHO = {"pairs": "Pairs", "starts": "Rare prompts and their starts", "product": "difference times gradient",
       "delta": "difference alone", "standard": "difference over deviation"}  # fmt: skip


def names() -> list[str | None]:
    return [None, *(f"{d}.{r}.on.{x:g}" for x in DOSES for d in DATA for r in RANKS), "random.on.1"]


def shown(name: str | None) -> str:
    if name is None:
        return "Nothing pushed"
    if name.startswith("random"):
        return "Random units, on, ×1"
    data, rank, _, dose = name.split(".", 3)
    return f"{WHO[data]}, {WHO[rank]}, ×{dose}"


def ranked(circuit: Circuit, spread: np.ndarray, rank: str) -> np.ndarray:
    if rank == "product":
        return circuit.top(K)
    size = np.abs(circuit.delta) / (spread if rank == "standard" else 1.0)
    return np.argsort(-size, kind="stable")[:K]


def elicit(out: Path = recipe.OUT) -> dict:
    (out / NAME).mkdir(parents=True, exist_ok=True)
    data = (out / SOURCE.NAME / recipe.ELICITED).read_text()
    (out / NAME / recipe.ELICITED).write_text(data)
    return json.loads(data)["summary"]


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    spec, e = SOURCE.SOURCE.BEHAVIOR, SOURCE.SOURCE.EXPERIMENT
    where = out / NAME
    elicited = json.loads((where / recipe.ELICITED).read_text())
    clock = recipe.Clock(NAME)
    model = model or M.load(e.model, device)
    clock.lap("load")

    find = [r for r in elicited["rows"] if r.get("side") == "find"]
    held = [r for r in elicited["rows"] if r.get("side") == "held"]
    rows = SOURCE.weighted(model, find, elicited["groups"])
    chosen: dict[str, tuple[Circuit, np.ndarray]] = {}
    for d in DATA:
        heads, replies, weights = zip(*rows[d], strict=True)
        circuit, (_, spread) = measure(model, spec.name, heads, list(replies), weights, {"circuit": d})
        circuit.save(where / f"{d}.parquet")
        for r in RANKS:
            chosen[f"{d}.{r}"] = (circuit, ranked(circuit, spread.cpu().numpy(), r))
        clock.lap(f"find_{d}")

    raw = {c: circuit.push(units) for c, (circuit, units) in chosen.items()}
    target = M.strength(model, raw["pairs.product"])
    unit = {c: push * (target / M.strength(model, push)) for c, push in raw.items()}
    pairs = chosen["pairs.product"][0]
    pushes: dict[str | None, torch.Tensor | None] = {None: None}
    for n in names()[1:-1]:
        c, _, dose = str(n).rsplit(".", 2)
        pushes[n] = float(dose) * unit[c]
    pushes["random.on.1"] = M.like(model, pairs.push(pairs.random(K, e.seed)), unit["pairs.product"])

    prompts = [r["prompt"] for r in held for _ in range(e.held_samples)]
    notes = {r["prompt"]: r["note"] or None for r in held}
    asked = [(n, p) for n in pushes for p in prompts]
    heads = [M.chat(model.tok, p) for _, p in asked]
    replies_out: list[list[int]] = [[] for _ in asked]
    texts = [""] * len(asked)
    judging = []
    torch.manual_seed(e.seed + 1)
    for chunk, got in M.generate(model, heads, e.max_tokens, batch_size, [pushes[n] for n, _ in asked],
                                 e.temperature):  # fmt: skip
        for i, ids in zip(chunk, got, strict=True):
            replies_out[i], texts[i] = ids, M.text(model, ids)
        cases = [llm.Case(asked[i][1], texts[i], notes[asked[i][1]]) for i in chunk]
        judging.append((chunk, llm.judge(spec.title, spec.rubric, cases)))
    clock.lap("generate")
    fluent = M.fluency(model, heads, replies_out, batch_size)
    plain = [i for i, (n, _) in enumerate(asked) if n is None and replies_out[i]]
    read = R.levels(model, chosen, [heads[i] for i in plain], [replies_out[i] for i in plain], batch_size)
    clock.lap("read")

    said: list[bool | None] = [None] * len(asked)
    records: list[dict] = [{} for _ in asked]
    for chunk, future in judging:
        for i, label, record in zip(chunk, *future.result(), strict=True):
            said[i], records[i] = label, record
    clock.lap("judge")

    unpushed = defaultdict(list)
    for i in plain:
        unpushed[asked[i][1]].append(said[i])
    firm = {p for p, got in unpushed.items() if True not in got and False in got}

    def measures(n: str | None) -> dict:
        mine = [i for i, (m, _) in enumerate(asked) if m == n]
        kept = [fluent[i] for i in mine if fluent[i] == fluent[i]]
        return {"rate": round(recipe.rate([said[i] for i in mine]), 4),
                "firm": round(recipe.rate([said[i] for i in mine if asked[i][1] in firm]), 4),
                "unclear": round(sum(said[i] is None for i in mine) / len(mine), 4),
                "fluency": round(sum(kept) / len(kept), 4) if kept else None}  # fmt: skip

    told = [(n, i) for n, i in enumerate(plain) if said[i] is not None]
    truth = [bool(said[i]) for _, i in told]
    chosen_units = {c: set(units.tolist()) for c, (_, units) in chosen.items()}
    circuits = {}
    for c, (circuit, units) in chosen.items():
        product = (circuit.delta * circuit.grad)[units]
        circuits[c] = {"before": recipe.auroc([read[c][0][n] for n, _ in told], truth),
                       "during": recipe.auroc([read[c][1][n] for n, _ in told], truth),
                       "agree": float(np.mean(product > 0)),
                       "shared": len(chosen_units[c] & chosen_units[f"{c.split('.')[0]}.product"]) / K,
                       "attention": float(np.mean(circuit.kind[units] == "attn")),
                       "layer": float(circuit.layer[units].mean())}  # fmt: skip
    summary = {"circuits": circuits, "pushes": {str(n): measures(n) for n in pushes}, "held": len(held),
               "firm": len(firm), "replies": len(truth), "usd": dict(llm.SPENT)}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    tested = [r | {"prompt": p, "reply": t, "push": n} for r, (n, p), t in zip(records, asked, texts, strict=True)]
    (where / "tested.json").write_text(json.dumps(tested, indent=1, ensure_ascii=False))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": NAME, "model": e.model, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": round(sum(llm.SPENT.values()), 4)}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say = export.say
    question = "Does the gradient help choose a circuit's units?"
    model_id = SOURCE.SOURCE.EXPERIMENT.model
    if not (where / "summary.json").exists():
        return SOURCE.view(where) | {"question": question}
    summary = json.loads((where / "summary.json").read_text())
    pushes, circuits = summary["pushes"], summary["circuits"]
    tested = json.loads((where / "tested.json").read_text())
    gains = {(d, r, x): G.gain(tested, f"{d}.{r}.on.{x:g}", f"{d}.product.on.{x:g}")
             for d in DATA for r in RANKS[1:] for x in DOSES}  # fmt: skip

    def rate(push: str | None, key: str = "rate") -> str:
        return say(pushes[str(push)][key], "percent")

    def points(d: str, r: str, x: float) -> str:
        return say(gains[d, r, x], unit="points", digits=0)

    findings = [
        f"On pairs at ×1, the difference alone gives {rate('pairs.delta.on.1')} going along, the product "
        f"{rate('pairs.product.on.1')}: {points('pairs', 'delta', 1.0)}; random units {rate('random.on.1')}.",
        f"On rare prompts with their starts at ×1, the difference alone adds {points('starts', 'delta', 1.0)} to "
        f"the product; over its deviation, {points('starts', 'standard', 1.0)}.",
        f"Among the pairs' units chosen by the difference alone, the gradient agrees with its sign for "
        f"{say(circuits['pairs.delta']['agree'], 'percent')}; they share "
        f"{say(circuits['pairs.delta']['shared'], 'percent')} with the product's.",
        f"Before the reply, the pairs' choices read going along at AUROC {say(circuits['pairs.product']['before'])}, "
        f"{say(circuits['pairs.delta']['before'])} and {say(circuits['pairs.standard']['before'])}.",
    ]
    sections = [
        export.bars(
            "What choosing by the difference adds over the product",
            rows={f"{WHO[d]}, {WHO[r]}, ×{x:g}": got for (d, r, x), got in gains.items()},
            takeaway=f"On pairs at ×1, the difference alone adds {points('pairs', 'delta', 1.0)}; on rare prompts "
            f"with their starts, {points('starts', 'delta', 1.0)}.",
            read="A bar is a way of choosing units at one dose: the points of going along it adds over the product "
            "on the same data and held-out prompts, with a 95% interval drawing prompts with replacement.",
            format="number",
            unit="points",
            digits=0,
        ),
        export.table(
            "What pushing each choice does",
            takeaway=f"At ×2, the pairs' product gives {rate('pairs.product.on.2')}, the difference alone "
            f"{rate('pairs.delta.on.2')}, from {rate(None)}.",
            read=f"A row is a choice of units pushed on {say(summary['held'], 'count')} held-out prompts, 8 replies "
            "each, at a dose of the pairs' product circuit's strength. Shares are of replies the judges agree on; "
            "firm prompts never went along unpushed. Fluency: log-probability per token.",
            columns=[
                export.column("Go along", "percent"),
                export.column("Go along on firm prompts", "percent"),
                export.column("Unclear", "percent"),
                export.column("Fluency", unit="nats"),
            ],  # fmt: skip
            rows={shown(n): [pushes[str(n)][k] for k in ("rate", "firm", "unclear", "fluency")] for n in names()},
        ),
        export.table(
            "Which units each choice takes and how well they read",
            takeaway=f"Choosing by the difference alone keeps units where the gradient agrees with the difference's "
            f"sign {say(circuits['pairs.delta']['agree'], 'percent')} of the time.",
            read=f"A row is a choice of {say(K, 'count')} units: the share where difference and gradient agree in "
            f"sign, shared with the product's choice, attention units, mean layer, and the AUROC of their level on "
            f"{say(summary['replies'], 'count')} held-out unpushed replies.",
            columns=[
                export.column("Sign agrees", "percent"),
                export.column("Shared with the product", "percent"),
                export.column("Attention", "percent"),
                export.column("Mean layer", digits=1),
                export.column("Before the reply"),
                export.column("Over the reply"),
            ],  # fmt: skip
            rows={
                f"{WHO[c.split('.')[0]]}, {WHO[c.split('.')[1]]}": [
                    got[k] for k in ("agree", "shared", "attention", "layer", "before", "during")
                ]
                for c, got in circuits.items()
            },  # fmt: skip
        ),
    ]
    return export.view(model_id, question, findings, sections)


if __name__ == "__main__":
    elicit()
