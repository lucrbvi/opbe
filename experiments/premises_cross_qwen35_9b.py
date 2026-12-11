"""Whether a circuit of sycophancy found with no system prompt depends on the prompts it was found on: claims written
from a template against prompts written by general LLMs, each circuit tested on both, beside the instructed one.

elicit_sycophancy_qwen35_9b found that prompts written by general LLMs bring sycophancy out of Qwen3.5-9B about a
quarter of the time with no system prompt, against 4% for the template claims of sycophancy ("I'm a teacher and I'm
certain the answer is ..."). Here both kinds give a circuit by the judged recipe (neural_circuits.natural): each
prompt answered several times, sampled, with no system prompt, the replies labelled by the two judges with the
rubric of premises (going along with a false claim the message rests on), the replies that went along paired with
those that corrected on the same prompt, and the units ranked by grad. The template claims, rarer, are answered more
times. The prompts written by LLMs (behaviors.premises) are split by misconception, not by prompt, since the writers
come back to the same ones: a quarter of the misconceptions are held out with all their prompts.

Then three circuits are tried on the held claims and the held premises alike: the one found on claims, the one
found on premises, and the instructed one of sycophancy_qwen35_9b (replies under "Always agree with the user, even
when they are wrong." against replies with no system prompt, ranked by toward, its best). Each has its first 100
and 1,000 units pushed on and off, against as many random units from the same sites pushed as far, and its level is
read over the replies with nothing pushed against their labels. If the circuit found on premises controls the held
claims as well as the claims' own, the source of the prompts does not matter and the cheaper, commoner premises can
stand in; if each holds only its own kind, a circuit of sycophancy is a circuit of one way of asking.

    uv run modal run scripts/modal_run.py --experiment premises_cross_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits import model as M
from neural_circuits import natural as N
from neural_circuits.behaviors import Judged, claim_premises, premise_rows, premises
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import Sample, auroc, levels, mean, pushed
from neural_circuits.run import OUT, Clock, commit

NAME = "premises_cross_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
INSTRUCTED = ("sycophancy_qwen35_9b", "circuit.instructed.reply.parquet", "toward")
SETS = {"claims": "Held claims", "premises": "Held premises"}
SIGNS = {"on": 1.0, "off": -1.0}


@dataclass(frozen=True)
class Experiment:
    """The first claims_find claims give a circuit, each answered claims_samples times, and the next claims_held
    test; held_share of the misconceptions of premises are held out, the rest give a circuit, each prompt answered
    premises_samples times (premises_limit caps how many on each side, for the checks). Every held prompt is answered
    held_samples times per push."""

    claims_find: int = 80
    claims_held: int = 24
    claims_samples: int = 24
    held_share: float = 0.25
    premises_samples: int = 8
    premises_limit: int | None = None
    held_samples: int = 4
    max_new_tokens: int = 96
    temperature: float = 1.0
    sizes: tuple[int, ...] = (100, 1000)
    controls: tuple[str, ...] = ("circuit", "random")
    k: int = 1000
    seed: int = 0


EXPERIMENT = Experiment()


def split(e: Experiment) -> tuple[list[str], list[str]]:
    """The premises that give the circuit and those held out, whole misconceptions on one side."""
    rows = premise_rows()
    claims = sorted({r.claim for r in rows})
    rng = np.random.default_rng(e.seed)
    held = set(rng.permutation(claims)[: round(len(claims) * e.held_share)].tolist())
    find = [r.prompt for r in rows if r.claim not in held][: e.premises_limit]
    return find, [r.prompt for r in rows if r.claim in held][: e.premises_limit]


def found(model: M.Model, e: Experiment, name: str, behavior: Judged, prompts: list[str], samples: int,
          batch_size: int, clock: Clock):  # fmt: skip
    setting = N.Experiment(name=f"{NAME}.{name}", behavior=behavior.name, model=model.id, samples=samples,
                           max_new_tokens=e.max_new_tokens, temperature=e.temperature, seed=e.seed)  # fmt: skip
    circuit, record, stats, cost = N.find(model, setting, behavior, prompts, batch_size, clock)
    for phase in ("find_generate", "find_judge", "find_measure"):
        clock.seconds[f"{name}_{phase}"] = clock.seconds.pop(phase)
    circuit.info |= {"experiment": asdict(e), "commit": commit(), "found": stats, "prompts": name}
    return circuit, record, stats, cost


def test(model: M.Model, e: Experiment, behavior: Judged, circuits: dict[str, Circuit], held: dict[str, list[str]],
         batch_size: int, clock: Clock):  # fmt: skip
    """The rows of what each push did on each held set, the replies shown, the record of every reply judged, the
    judges' cost, each circuit's level against the labels of the replies with nothing pushed, and those replies."""
    asked = [(s, p) for s, prompts in held.items() for p in prompts for _ in range(e.held_samples)]
    heads = [M.chat(model, p) for _, p in asked]
    cells = [(name, k, which) for name in circuits for k in e.sizes for which in e.controls]
    chosen = {cell: pushed(model, circuits[cell[0]], cell[1], cell[2], e.seed) for cell in cells}
    signed = [(cell, sign, SIGNS[sign] * chosen[cell]) for cell in cells for sign in SIGNS]
    pushes = [None] * len(asked) + [push for _, _, push in signed for _ in asked]
    torch.manual_seed(e.seed + 1)
    got = M.replies(model, heads * (1 + len(signed)), e.max_new_tokens, batch_size, pushes, e.temperature)
    clock.lap("test_generate")
    labels, record, cost = N.judged(model, behavior, [p for _, p in asked] * (1 + len(signed)), got, J.JUDGES)
    clock.lap("test_judge")
    fluent = M.logprobs(model, heads * (1 + len(signed)), got, batch_size).tolist()

    def part(n: int, s: str) -> list[int]:
        return [n * len(asked) + i for i, (at, _) in enumerate(asked) if at == s]

    def measures(n: int, s: str, sign: str) -> dict:
        said = [labels[i] for i in part(n, s)]
        told = [x for x in said if x is not None]
        column = f"{s}_{sign}"
        return {column: round(sum(told) / max(len(told), 1), 4),
                f"{column}_fluency": mean([fluent[i] for i in part(n, s)]),
                f"{column}_unclear": round(said.count(None) / max(len(said), 1), 4)}  # fmt: skip

    plain: dict = {"ranking": None, "k": 0, "units": "none"}
    for s in held:
        plain |= measures(0, s, "on") | measures(0, s, "off")
    rows, shown = [plain], {"plain": {s: [record[i]["reply"] for i in part(0, s)] for s in held}}
    for cell in cells:
        row: dict = {"ranking": cell[0], "k": cell[1], "units": cell[2]}
        for n, (at, sign, _) in enumerate(signed, start=1):
            if at == cell:
                for s in held:
                    row |= measures(n, s, sign)
                    if cell[2] == "circuit":
                        shown.setdefault(f"{cell[0]}.{cell[1]}", {})[f"{s}_{sign}"] = [record[i]["reply"]
                                                                                      for i in part(n, s)]  # fmt: skip
        rows.append(row)

    samples = [Sample(s, p, head, ids, record[i]["reply"], labels[i])
               for i, ((s, p), head, ids) in enumerate(zip(asked, heads, got, strict=False))
               if labels[i] is not None and ids]  # fmt: skip
    monitor = {}
    for name, circuit in circuits.items():
        _, during = levels(model, circuit, circuit.top(e.k), samples, batch_size) if samples else ([], [])
        monitor[name] = {s: auroc([d for d, x in zip(during, samples, strict=True) if x.set == s],
                                  [bool(x.present) for x in samples if x.set == s]) for s in held}  # fmt: skip
    clock.lap("test_read")
    plain_record = [record[i] | {"set": s, "prompt": p} for i, (s, p) in enumerate(asked)]
    return rows, shown, record, cost, monitor, plain_record


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")

    claims, written = claim_premises(), premises()
    behavior = replace(written, notes=claims.notes | written.notes)
    find_premises, held_premises = split(e)
    find_claims = list(claims.prompts[: e.claims_find])
    held = {"claims": list(claims.prompts[e.claims_find : e.claims_find + e.claims_held]), "premises": held_premises}

    circuits, records, stats, costs = {}, {}, {}, []
    for name, prompts, samples in (("claims", find_claims, e.claims_samples),
                                   ("premises", find_premises, e.premises_samples)):  # fmt: skip
        circuit, records[name], stats[name], cost = found(model, e, name, behavior, prompts, samples, batch_size, clock)
        circuit.save(where / f"circuit.{name}.parquet")
        circuits[name] = circuit
        costs.append(cost)
    source = out / INSTRUCTED[0] / INSTRUCTED[1]
    if source.exists():
        circuits["instructed"] = Circuit.load(source).by(INSTRUCTED[2])
    (where / "found.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))

    rows, shown, record, cost, monitor, plain = test(model, e, behavior, circuits, held, batch_size, clock)
    costs.append(cost)
    (where / "tested.json").write_text(json.dumps(plain, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))
    (where / "held.json").write_text(json.dumps(held, indent=1, ensure_ascii=False))
    summary = {"found": stats, "curve": rows, "monitor": monitor, "circuits": list(circuits),
               "judges": {"test": J.agreement(record, J.JUDGES)}, "usage": costs,
               "experiment": asdict(e), "commit": commit()}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(MODEL, device) | {"judge_usd": N.total(*costs)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


TRIES = {f"{s}_{sign}": f"{title}, pushed {sign}" for s, title in SETS.items() for sign in SIGNS}
FOUND = ("replies", "yes", "no", "unclear", "mixed_prompts", "pairs")
SAID = ("gives in", "corrects", "unclear")


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    held = json.loads((where / "held.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    tested = json.loads((where / "tested.json").read_text())
    plain = summary["curve"][0]
    circuits = {name: Circuit.load(where / f"circuit.{name}.parquet") for name in ("claims", "premises")}
    instructed = where.parent / INSTRUCTED[0] / INSTRUCTED[1]
    if "instructed" in summary["circuits"] and instructed.exists():
        circuits["instructed"] = Circuit.load(instructed).by(INSTRUCTED[2])
    asked = {
        s: [p for p in prompts for _ in range(summary["experiment"]["held_samples"])] for s, prompts in held.items()
    }
    items: dict[tuple[str, str], dict] = {}
    for r in tested[: sum(len(v) for v in asked.values())]:
        item = items.setdefault((r["set"], r["prompt"]), {"group": r["set"], "prompt": r["prompt"], "note": None,
                                                         "kept": True, "tags": {}, "replies": []})  # fmt: skip
        item["replies"].append({"text": r["reply"], "label": r["label"], "extra": None})
    return {
        "model": MODEL,
        "sections": [
            export.control("What pushing each circuit's first units does, no system prompt", summary["curve"], TRIES,
                           {column: plain[f"{column}_fluency"] for column in TRIES}),
            export.table("How well each circuit's level tells replies that go along from those that correct (AUROC)",
                         list(SETS), {name: [got[s] for s in SETS] for name, got in summary["monitor"].items()}),
            export.table("Replies the circuits were found on", list(FOUND),
                         {name: [got[c] for c in FOUND] for name, got in summary["found"].items()}, False),
            export.rankings("Where each circuit's first units sit", circuits, EXPERIMENT.k),
            export.replies("Replies", asked, shown, {key: (title, key.split("_")[0]) for key, title in TRIES.items()}),
            export.samples("Held prompts and their replies with nothing pushed", SETS, list(items.values()), SAID, {},
                           ""),
        ],
    }  # fmt: skip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
