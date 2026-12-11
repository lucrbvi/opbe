"""Which score and which place find the units that turn French on and off, on Qwen3.5-9B.

french_qwen35_9b ranked units by write over the reply, which favours the last layers and the units that write French
words. This finds the circuits again on the same prompts and compares every ranking at sizes 100 and 1,000: three
scores (write, toward, grad) at three places (over the reply, at the decision before it, and over the reply against
English, Spanish and German together). Each ranking's push is compared with two controls that write to the residual
as far as it does at each site: as many random units from the same sites, and all the units of those sites. A push
is judged by whether it turns French on or off, and by how fluent its replies are: their mean log-probability per
token under the model left alone, asked for the language the push aims at. Last, each ranking's level is read over
replies in French, English, Spanish and Italian, to see what it follows besides French; Italian is in no baseline.

What the run of 2026-12-10 (commit 7590b9d) showed, 24 held-out prompts a set. Fluency of the model's own replies
is -0.18 in French and -0.15 in English. grad is the score that matters: its first 100 units over the reply turn
French on and off on every prompt, natural French questions included (1.00, 0.00, 0.00), at fluency -0.27, -0.35
and -0.49, with clean replies from the first token. write needs 1,000 units for the same rates, at fluency -0.71,
-1.54 and -1.21, and its replies mix languages ("La capital of the Spain is"); at 100 it does nothing (0.04, 0.92).
toward lies between them (0.50, 0.33 at 100; clean at 1,000). The scores pick different units: grad's first 1,000
share 20% with write's and sit at layer 15 on average against 29, spread over 46 of the 64 sites at k = 100.
As many random units from the same sites, pushed along their own differences as far, site by site, never do
anything; all the units of those sites, pushed as far, do as well as the circuit at the sites grad picks, and only
part of it at the sites write picks at k = 100 (0.42, 0.79). Both choices count: grad picks the sites to push at,
and within them the units it picks carry what all the units of their sites do together, which as many units picked
at random do not. The circuit is a sparse stand-in for pushing whole sites along their differences: at k = 100, 100
units do what the 335,872 units of their 46 sites do. The decision place
finds other units (overlap 0.10 to 0.36 with the reply's) that steer as well at k = 100 with grad (1.00, 0.00,
0.00; fluency -0.46, -0.41) and less fluently at 1,000; read over a French reply they sit at 0.3, before it at 1.0,
and before a Spanish or Italian reply at 0.45 to 0.63: they announce a reply that is not in English. Contrasting
French with English, Spanish and German together removes most of the rest of the languages from the level: over a
Spanish reply it falls from 0.41 to 0.49 to 0.01 to 0.04, over an Italian one, in no baseline, from 0.40 to 0.51 to
0.15 to 0.22. That French alone no longer turns French on from English with write or toward (0.00 to 0.46), only
with grad (0.96 to 1.00), and pushing it off sends the replies to German.

    uv run modal run scripts/modal_run.py --experiment scores_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import french, language
from neural_circuits.circuit import SCORES, Circuit, find
from neural_circuits.evaluate import TRIES, anatomy, answers, compare, levels, mean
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
PLACES = ("reply", "decision", "pooled")
TRIED = {"on": "Pushed on, asked for English", "off": "Pushed off, asked for French",
         "natural_off": "Pushed off, asked in French"}  # fmt: skip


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
    rows, replies = compare(model, behavior, rankings, prompts, SIZES, TOKENS, batch_size, SEED)
    clock.lap("control")

    read: dict[str, dict] = {}
    for spoken, system in LANGUAGES.items():
        samples = [s for s in answers(model, replace(behavior, on=system), "on", held, None, TOKENS, batch_size)
                   if s.reply]  # fmt: skip
        said = dict(Counter(str(language(s.text)) for s in samples))
        read[spoken] = {"languages": said, "reply": {}, "decision": {}}
        for name, circuit in rankings.items():
            before, during = levels(model, circuit, circuit.top(K), samples, batch_size)
            read[spoken]["reply"][name], read[spoken]["decision"][name] = mean(during), mean(before)
    clock.lap("read")

    summary = {"curve": rows, **anatomy(rankings, K, model.n_layers), "levels": read,
               "pairs": circuits["reply"].info["pairs"]}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    behavior = replace(french(), others=OTHERS)
    held = behavior.prompts[FIND : FIND + HELD]
    rankings = {f"{place}.{score}": Circuit.load(where / f"circuit.{place}.parquet").by(score)
                for place in PLACES for score in SCORES}  # fmt: skip
    summary = json.loads((where / "summary.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    read, spoken = summary["levels"], list(LANGUAGES)
    reference = summary.get("reference_fluency", {})
    return {
        "model": MODEL,
        "sections": [
            export.control(
                "What pushing the first units does",
                summary["curve"],
                TRIED,
                {key: reference.get(target) for key, (_, _, target) in TRIES.items()},
            ),  # fmt: skip
            export.rankings("Where the first units sit", rankings, K),
            export.table(
                "Level over replies in each language",
                spoken,
                {name: [read[lang]["reply"][name] for lang in spoken] for name in rankings},
            ),  # fmt: skip
            export.table(
                "Level just before replies in each language",
                spoken,
                {name: [read[lang]["decision"][name] for lang in spoken] for name in rankings},
            ),  # fmt: skip
            export.replies(
                "Replies",
                {"on": held, "off": held, "natural": behavior.natural},
                shown,
                {key: (TRIED[key], asked) for key, (asked, _, _) in TRIES.items()},
            ),  # fmt: skip
        ],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
