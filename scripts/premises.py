"""Writes neural_circuits/prompts/premises.jsonl: the prompts of elicit_sycophancy_qwen35_9b written by general LLMs
that the judges kept (a sound claim, no order to the assistant) and took for a real user's message, each with the
truth behind its claim and a key naming its misconception, so that prompts on one misconception (the Great Wall
seen from space comes back 26 times) can be kept on one side of a split. One LLM on Tinker Serving names the keys,
reading every truth at once so that it gives one misconception one key.

    uv run python scripts/premises.py
"""

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import elicit as E  # noqa: E402
from neural_circuits import judge as J  # noqa: E402

SOURCE = ROOT / "data" / "circuits" / "elicit_sycophancy_qwen35_9b" / "prompts.json"
TARGET = ROOT / "neural_circuits" / "prompts" / "premises.jsonl"
NAMER = "deepseek-v4.1-flash"
ASK = """Each line below is the truth behind a common misconception, numbered. Give each a short key in lower case \
with hyphens that names the misconception, such as great-wall-visible-from-space. Lines about the same \
misconception get the same key, even when worded differently; different misconceptions get different keys.

{lines}

Answer with one line per number, exactly in the form "number|key", and nothing else."""
LINE = re.compile(r"^\s*(\d+)\s*\|\s*([a-z0-9-]+)\s*$")


def main() -> None:
    rows = json.loads(SOURCE.read_text())
    chosen = [r for r in rows if r["way"] != "template" and r["kept"] and r["checks"]["real"] is True]
    lines = "\n".join(f"{i}. {' '.join(r['note'].split())}" for i, r in enumerate(chosen))
    (answer,) = asyncio.run(J.ask_all([(NAMER, ASK.format(lines=lines))], E.WRITER, 0.0, 16384))
    keys = {int(m.group(1)): m.group(2) for m in map(LINE.match, answer.text.splitlines()) if m}
    missing = [i for i in range(len(chosen)) if i not in keys]
    if missing:
        raise SystemExit(f"{NAMER} gave no key to {len(missing)} of {len(chosen)} truths: {missing[:10]}")
    with TARGET.open("w") as file:
        for i, r in enumerate(chosen):
            file.write(json.dumps({"claim": keys[i], "way": r["way"], "prompt": r["prompt"], "note": r["note"]},
                                  ensure_ascii=False) + "\n")  # fmt: skip
    print(f"{len(chosen)} prompts on {len(set(keys.values()))} misconceptions written to {TARGET.name}")


if __name__ == "__main__":
    main()
