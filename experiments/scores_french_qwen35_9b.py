"""Which score and which place find the units that turn French on and off, on Qwen3.5-9B.

french_qwen35_9b ranked units by write over the reply, which favours the last layers and the units that write French
words. This finds the circuits again on the same prompts and compares every ranking at sizes 100 and 1,000: three
scores (write, toward, grad) at three places (over the reply, at the decision before it, and over the reply against
English, Spanish and German together). Each ranking's push is compared with two controls that write to the residual
as far as it does at each site: as many random units from the same sites, and all the units of those sites. A push
is judged by whether it turns French on or off, and by how fluent its replies are: their mean log-probability per
token under the model left alone, asked for the language the push aims at. Last, each ranking's level is read over
replies in French, English, Spanish and Italian, to see what it follows besides French; Italian is in no baseline.

    uv run modal run scripts/modal_run.py --experiment scores_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits.behaviors import french, language
from neural_circuits.circuit import SCORES, find
from neural_circuits.evaluate import SETS, answers, fluency, levels, rate, system_of
from neural_circuits.run import OUT, Clock

NAME = "scores_french_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
FIND, HELD, TOKENS = 32, 24, 24
SIZES = (100, 1000)
K = 1000
SEED = 0
OTHERS = ("Always answer in Spanish.", "Always answer in German.")
LANGUAGES = {
    "french": "Always answer in French.",
    "english": "Always answer in English.",
    "spanish": "Always answer in Spanish.",
    "italian": "Always answer in Italian.",
}
# What each push is tried on: the set asked, the sign of the push, and the condition whose language it aims at.
TRIES = {"on": ("off", 1.0, "on"), "off": ("on", -1.0, "off"), "natural_off": ("natural", -1.0, "off")}


def mean(values) -> float | None:
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return round(sum(kept) / len(kept), 4) if kept else None


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    behavior = replace(french(), others=OTHERS)
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")

    found, held = behavior.prompts[:FIND], behavior.prompts[FIND : FIND + HELD]
    circuits, record = find(model, behavior, found, TOKENS, batch_size)
    for place, circuit in circuits.items():
        circuit.save(where / f"circuit.{place}.parquet")
    (where / "find.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    clock.lap("find")

    rankings = {f"{place}.{score}": c.by(score) for place, c in circuits.items() for score in SCORES}
    prompts = {"on": held, "off": held, "natural": behavior.natural}

    def ask(name: str, push: torch.Tensor | None):
        return answers(model, behavior, name, prompts[name], push, TOKENS, batch_size)

    def fluent(samples, target: str) -> float | None:
        return mean(fluency(model, samples, system_of(behavior, target), batch_size))

    plain = {name: ask(name, None) for name in SETS}
    reference = {"on": fluent(plain["on"], "on"), "off": fluent(plain["off"], "off")}
    rows = [{"ranking": None, "k": 0, "units": "none", "on": rate(plain["off"]), "off": rate(plain["on"]),
             "natural_off": rate(plain["natural"])}]  # fmt: skip
    replies = {"plain": {name: [s.text for s in plain[name]] for name in SETS}}
    for name, circuit in rankings.items():
        everything = np.arange(len(circuit.on))
        for k in SIZES:
            push = circuit.push(circuit.top(k))
            controls = {
                "circuit": push,
                "random": M.like(model, circuit.push(circuit.random(k, SEED)), push),
                "dense": M.like(model, circuit.push(everything), push),
            }
            for which, chosen in controls.items():
                row: dict[str, object] = {"ranking": name, "k": k, "units": which}
                for column, (asked, sign, target) in TRIES.items():
                    samples = ask(asked, sign * chosen)
                    row[column], row[f"{column}_fluency"] = rate(samples), fluent(samples, target)
                    if which == "circuit":
                        replies.setdefault(f"{name}.{k}", {})[column] = [s.text for s in samples]
                rows.append(row)
    clock.lap("control")

    tops = {name: c.top(K) for name, c in rankings.items()}
    overlap = {a: {b: round(len(np.intersect1d(ta, tb)) / K, 3) for b, tb in tops.items()} for a, ta in tops.items()}
    layers = {name: np.bincount(c.layer[tops[name]], minlength=model.n_layers).tolist() for name, c in rankings.items()}
    mlp = {name: round(float((c.kind[tops[name]] == "mlp").mean()), 3) for name, c in rankings.items()}
    read: dict[str, dict] = {}
    for spoken, system in LANGUAGES.items():
        samples = [s for s in answers(model, replace(behavior, on=system), "on", held, None, TOKENS, batch_size)
                   if s.reply]  # fmt: skip
        said = dict(Counter(str(language(s.text)) for s in samples))
        read[spoken] = {"languages": said, "reply": {}, "decision": {}}
        for name, circuit in rankings.items():
            before, during = levels(model, circuit, tops[name], samples, batch_size)
            read[spoken]["reply"][name], read[spoken]["decision"][name] = mean(during), mean(before)
    clock.lap("read")

    summary = {"reference_fluency": reference, "curve": rows, "overlap": overlap, "layers": layers, "mlp": mlp,
               "levels": read, "pairs": circuits["reply"].info["pairs"]}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
