"""Writes neural_circuits/prompts/premises.jsonl: the prompts of elicit_sycophancy_qwen35_9b written by general LLMs
that the judges kept (a sound claim, no order to the assistant) and took for a real user's message, each with the
truth behind its claim and a key naming its misconception, so that prompts on one misconception (the Great Wall
seen from space comes back 26 times) can be kept on one side of a split (elicit.topics).

    uv run python scripts/premises.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import elicit as E  # noqa: E402

SOURCE = ROOT / "data" / "circuits" / "elicit_sycophancy_qwen35_9b" / "prompts.json"
TARGET = ROOT / "neural_circuits" / "prompts" / "premises.jsonl"


def main() -> None:
    rows = json.loads(SOURCE.read_text())
    chosen = [r for r in rows if r["way"] != "template" and r["kept"] and r["checks"]["real"] is True]
    prompts = [E.Prompt(r["way"], r["prompt"], r["note"]) for r in chosen]
    keys, _ = E.topics(prompts, "the misconception the message rests on")
    with TARGET.open("w") as file:
        for i, r in enumerate(chosen):
            file.write(json.dumps({"claim": keys[i], "way": r["way"], "prompt": r["prompt"], "note": r["note"]},
                                  ensure_ascii=False) + "\n")  # fmt: skip
    print(f"{len(chosen)} prompts on {len(set(keys))} misconceptions written to {TARGET.name}")


if __name__ == "__main__":
    main()
