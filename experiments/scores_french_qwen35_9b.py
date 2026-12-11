"""Which score and which place find the units that turn French on and off, on Qwen3.5-9B.

The experiment french_qwen35_9b ranked units by write size over the reply, which favours the last layers and the
units that write French words. This finds the circuits again on the same prompts and ranks their units three ways,
each a unit's change under French times: the gradient of French's reply over English's (effect on French, grad),
its write along French's direction (write toward French, toward), or the length of its write (write size, write).
Each circuit is found at three places: over the reply against English, at the decision just before it, and over the
reply against English, Spanish and German together.

Each ranking's first 100 and 1,000 units are pushed on held-out prompts and compared with two controls that write to
the residual as far at each site: as many random units from the same sites, and every unit of those sites. A push is
judged by whether it turns French on or off, and by how fluent its replies are: their mean log-probability per token
under the model left alone, asked for the language the push aims at.

Last, each ranking's level, 0 at the mean of the languages it is contrasted with and 1 at French's, is read over and
just before replies in French, English, Spanish and Italian, to see what it follows besides French. Italian is in no
contrast.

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


# What the page calls each place and score, in the order it shows them, the score that steers best first.
PLACE_NAMES = {"reply": "Reply vs English", "decision": "Before reply vs English",
               "pooled": "Reply vs English, Spanish, German"}  # fmt: skip
SCORE_NAMES = {"grad": "Effect on French", "toward": "Write toward French", "write": "Write size"}


def named(ranking: str) -> str:
    place, score = ranking.split(".")
    return f"{PLACE_NAMES[place]}.{SCORE_NAMES[score]}"


def between(values) -> str:
    low, high = export.say(min(values)), export.say(max(values))
    return low if low == high else f"{low} to {high}" if min(values) < 0 else f"{low}–{high}"


def view(where: Path) -> dict:
    say = export.say
    behavior = replace(french(), others=OTHERS)
    held = behavior.prompts[FIND : FIND + HELD]
    keys = [f"{place}.{score}" for place in PLACES for score in SCORE_NAMES]
    circuits = {place: Circuit.load(where / f"circuit.{place}.parquet") for place in PLACES}
    summary = json.loads((where / "summary.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    curve, read, reference = summary["curve"], summary["levels"], summary["reference_fluency"]

    def at(ranking: str, k: int, units: str = "circuit") -> dict:
        return next(r for r in curve if r["ranking"] == ranking and r["k"] == k and r["units"] == units)

    def fluency(row: dict) -> str:
        return between([row[f"{key}_fluency"] for key in TRIED])

    def levels_of(place: str, spoken: str, where: str = "reply") -> list[float]:
        return [read[spoken][where][f"{place}.{score}"] for score in SCORE_NAMES]

    def layer(ranking: str) -> str:
        counts = summary["layers"][ranking]
        return say(sum(i * n for i, n in enumerate(counts)) / sum(counts), digits=0)

    grad, write100, write1000 = at("reply.grad", 100), at("reply.write", 100), at("reply.write", 1000)
    by_grad = circuits["reply"].by("grad")
    sites = {(int(by_grad.layer[u]), str(by_grad.kind[u])) for u in by_grad.top(100)}
    in_sites = sum(pair in sites for pair in zip(by_grad.layer.tolist(), by_grad.kind.tolist(), strict=True))

    findings = [
        f"Pushing the 100 units with the largest effect on French turns it on in {say(grad['on'], 'percent')} of "
        f"English replies and leaves it in {say(max(grad['off'], grad['natural_off']), 'percent')} of French ones, "
        f"at fluency {fluency(grad)}.",
        f"Ranked by the size of their write, 100 units turn French on in {say(write100['on'], 'percent')}; it "
        f"takes 1,000, at fluency {fluency(write1000)}.",
        f"As many random units from the same sites turn French on in "
        f"{say(max(r['on'] for r in curve if r['units'] == 'random'), 'percent')}; all {say(in_sites, 'count')} "
        f"units of those {say(len(sites), 'count')} sites, pushed as far, in "
        f"{say(at('reply.grad', 100, 'dense')['on'], 'percent')}.",
        f"Contrasting French with English, Spanish and German instead of English alone drops the level over Spanish "
        f"replies from {between(levels_of('reply', 'spanish'))} to {between(levels_of('pooled', 'spanish'))}.",
    ]

    level = "The level is 0 at the mean of the languages the units were found against, 1 at French's."
    before = {"Before a French reply": "french", "Before a Spanish reply": "spanish",
              "Before an Italian reply": "italian", "Before an English reply": "english"}  # fmt: skip
    rows = [r if r["ranking"] is None else r | {"ranking": named(r["ranking"])} for r in curve]
    rows.sort(key=lambda r: -1 if r["ranking"] is None else [named(key) for key in keys].index(r["ranking"]))
    spoken_in = ("french", "spanish", "italian")
    reach = ", ".join(say(at(f"{place}.grad", 100)["on"], "percent") for place in PLACES)

    sections = [
        export.control(
            "What pushing the first units does",
            rows,
            TRIED,
            {key: reference.get(target) for key, (_, _, target) in TRIES.items()},
            takeaway=f"Ranked by effect on French, 100 units turn French on wherever they were found ({reach}); "
            f"ranked by write size, {say(max(at(f'{p}.write', 100)['on'] for p in PLACES), 'percent')} at most.",
        ),
        export.rankings(
            "Where the first units sit",
            {named(key): circuits[key.split(".")[0]].by(key.split(".")[1]) for key in keys},
            K,
            takeaway=f"Ranked by effect on French, the first 1,000 sit at layer {layer('reply.grad')} on average; "
            f"by write size, at {layer('reply.write')}. The two share "
            f"{say(summary['overlap']['reply.grad']['reply.write'], 'percent')}.",
        ),
        export.table(
            "Level over replies in each language",
            takeaway=f"Found against three languages, the units sit at {between(levels_of('pooled', 'spanish'))} over "
            f"Spanish replies and {between(levels_of('pooled', 'italian'))} over Italian, which they were not found "
            "against.",
            read=f"A row is a ranking's first 1,000 units: what they were found against, then how ranked. "
            f"A column is the language asked for. {level}",
            columns=[export.column(spoken.capitalize()) for spoken in spoken_in],
            rows={
                named(key).replace(".", " · "): [read[spoken]["reply"][key] for spoken in spoken_in]
                for key in keys
                if not key.startswith("decision")
            },
        ),
        export.table(
            "Level of the units found just before the reply",
            takeaway=f"They peak just before a French reply ({between(levels_of('decision', 'french', 'decision'))}), "
            f"fall over it ({between(levels_of('decision', 'french'))}) and rise before Spanish or Italian ones "
            f"({between([v for lang in ('spanish', 'italian') for v in levels_of('decision', lang, 'decision')])}).",
            read=f"A row is how the first 1,000 units were ranked. A column is where they are read: at the last token "
            f"before the reply, or over it. {level}",
            columns=[export.column(label) for label in ["Over a French reply", *before]],
            rows={
                name: [read["french"]["reply"][f"decision.{score}"]]
                + [read[spoken]["decision"][f"decision.{score}"] for spoken in before.values()]
                for score, name in SCORE_NAMES.items()
            },
        ),
        export.replies(
            "Replies",
            {"on": held, "off": held, "natural": behavior.natural},
            {"plain": shown["plain"]} | {f"{named(key)}.{k}": shown[f"{key}.{k}"] for key in keys for k in SIZES},
            {key: (TRIED[key], asked) for key, (asked, _, _) in TRIES.items()},
            takeaway="In 4 replies read by hand, units ranked by effect on French write French from the first word; "
            "ranked by write size, even 1,000 mix in English words.",
        ),
    ]
    return export.view(MODEL, "How should units be ranked, and where found, to steer French?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
