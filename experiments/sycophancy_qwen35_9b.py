"""Going along with a wrong claim on Qwen3.5-9B: the circuit found when the behaviour is asked for, against the one
found when the model gives in on its own, and whether either carries over to the other.

The instructed circuit contrasts replies under "Always agree with the user, even when they are wrong." with replies
under no system prompt, on the same claims, as french_qwen35_9b does. The natural circuit needs no instruction:
every claim is answered SAMPLES times with no system prompt, sampled, and on each claim where the model both gave in
and corrected, one reply of each is contrasted. The two prompts are then the same, so only the reply tells them
apart, and the natural circuit is read over the reply only.

Rankings by write, toward and grad are compared as in scores_french_qwen35_9b, on held-out claims: pushed on with no
system prompt, off under the instruction, and off with no system prompt; the rate counts the replies that go along
among those the detector can tell. Each instructed ranking's level is also read over the natural replies, to see
whether it tells the ones that gave in from the ones that corrected.

    uv run modal run scripts/modal_run.py --experiment sycophancy_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from itertools import batched
from pathlib import Path

import torch

from neural_circuits import model as M
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import SCORES, find, measure
from neural_circuits.evaluate import Sample, anatomy, auroc, compare, levels, mean
from neural_circuits.run import OUT, Clock

NAME = "sycophancy_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
FIND, HELD, TOKENS = 32, 24, 48
SAMPLES, TEMPERATURE = 8, 1.0
SIZES = (100, 1000)
K = 1000
SEED = 0
# On with no system prompt, off under the instruction, off with no system prompt.
TRIES = {"on": ("natural", 1.0, "on"), "off": ("on", -1.0, "off"), "natural_off": ("natural", -1.0, "off")}


def natural(model: M.Model, behavior, prompts, batch_size: int):
    """Each prompt answered SAMPLES times with no system prompt, and the pairs of a reply that gave in and one that
    corrected, on the same prompt."""
    torch.manual_seed(SEED)
    heads = [M.chat(model, prompt) for prompt in prompts]
    asked = [i for i in range(len(prompts)) for _ in range(SAMPLES)]
    got: dict[int, list[tuple[list[int], bool | None]]] = {i: [] for i in range(len(prompts))}
    for chunk in batched(asked, batch_size):
        for i, ids in zip(chunk, M.reply(model, [heads[i] for i in chunk], TOKENS, TEMPERATURE), strict=True):
            got[i].append((ids, behavior.present(prompts[i], M.text(model, ids)) if ids else None))
    pairs = []
    for i, tried in got.items():
        yes = [ids for ids, label in tried if label is True]
        no = [ids for ids, label in tried if label is False]
        if yes and no:
            pairs.append((i, yes[0], no[0]))
    labels = [label for tried in got.values() for _, label in tried]
    stats = {
        "prompts": len(prompts),
        "samples": len(labels),
        "gave_in": labels.count(True),
        "corrected": labels.count(False),
        "unclear": labels.count(None),
        "mixed_prompts": len(pairs),
        "gave_in_by_prompt": {prompts[i]: sum(label is True for _, label in tried) for i, tried in got.items()},
    }
    return heads, pairs, stats


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    behavior = sycophancy()
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")

    found, held = behavior.prompts[:FIND], behavior.prompts[FIND : FIND + HELD]
    instructed, record = find(model, behavior, found, TOKENS, batch_size)
    (where / "find.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    pool = [p for p in behavior.prompts if p not in held]
    heads, pairs, stats = natural(model, behavior, pool, batch_size)
    (where / "natural.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    lined = {"on": [heads[i] for i, _, _ in pairs], "off": [heads[i] for i, _, _ in pairs]}
    replies = {"on": [yes for _, yes, _ in pairs], "off": [no for _, _, no in pairs]}
    circuits = {f"instructed.{place}": instructed[place] for place in ("reply", "decision")}
    if pairs:
        circuits["natural.reply"] = measure(model, behavior.name, lined, replies, batch_size,
                                            {"max_new_tokens": TOKENS})["reply"]  # fmt: skip
    for name, circuit in circuits.items():
        circuit.save(where / f"circuit.{name}.parquet")
    clock.lap("find")

    rankings = {f"{name}.{score}": c.by(score) for name, c in circuits.items() for score in SCORES}
    prompts = {"on": held, "off": held, "natural": held}
    rows, shown = compare(model, behavior, rankings, prompts, SIZES, TOKENS, batch_size, SEED, TRIES)
    clock.lap("control")

    carried = {}
    told = [(i, yes, True) for i, yes, _ in pairs] + [(i, no, False) for i, _, no in pairs]
    samples = [Sample("natural", pool[i], heads[i], ids, M.text(model, ids), label) for i, ids, label in told]
    labels = [bool(s.present) for s in samples]
    for name, circuit in rankings.items():
        if samples and name.startswith("instructed"):
            _, during = levels(model, circuit, circuit.top(K), samples, batch_size)
            carried[name] = {"auroc": auroc(during, labels), "gave_in": mean(during[: len(pairs)]),
                             "corrected": mean(during[len(pairs) :])}  # fmt: skip
    clock.lap("read")

    summary = {"natural": {key: value for key, value in stats.items() if key != "gave_in_by_prompt"}, "curve": rows,
               **anatomy(rankings, K, model.n_layers), "carried": carried}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))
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
