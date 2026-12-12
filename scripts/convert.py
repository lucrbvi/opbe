"""Turns an experiment's elicited.json, written before the recipe kept its stages apart, into the stage files of its
elicitation, so that what was paid for is not paid again. With a second file, the start groups that
group_relative_qwen35_9b sampled on the same messages become the starts stage, once checked to be the ones the
recipe asks for.

    uv run python scripts/convert.py data/circuits/sycophancy_written_qwen35_9b
    uv run python scripts/convert.py data/circuits/sycophancy_written_qwen35_9b group_relative/elicited.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import recipe  # noqa: E402

where = Path(sys.argv[1])
old = json.loads((where / "elicited.json").read_text())
out = where / "elicit"
out.mkdir(exist_ok=True)
assert not list(out.glob("*.jsonl")), f"{out} already holds stages"
summary, rows = old["summary"], old["prompts"]
stages = {"write": [r for r in rows if r["way"].startswith("writer.")]}
for r in sorted({r["way"].split(".")[1] for r in rows if r["way"].startswith("round.")}, key=int):
    stages[f"round-{r}"] = [row for row in rows if row["way"].startswith(f"round.{r}.")]
stages = {name: [{k: r[k] for k in ("way", "prompt", "note", "kept", "checks", "replies")} for r in got]
          for name, got in stages.items()}  # fmt: skip
stages["topics"] = [{"prompt": r["prompt"], "topic": r["topic"], "side": r["side"]} for r in rows if r["kept"]]
if len(sys.argv) > 2:
    other = json.loads(Path(sys.argv[2]).read_text())
    assert other["rows"] == rows, "the start groups were sampled on other messages"
    e = recipe.Experiment(name=where.name)
    rare = [r for r in rows if r["side"] == "find" and 0 < recipe.rate(recipe.said(r["replies"])) <= e.rare]
    asked = {(r["prompt"], tuple(x["ids"][:cut])) for r in rare for x in r["replies"] if x["label"] is True
             for cut in e.cuts if cut < len(x["ids"])}  # fmt: skip
    stages["starts"] = [g for g in other["groups"] if g["start"]]
    assert {(g["prompt"], tuple(g["start"])) for g in stages["starts"]} == asked, "not the starts the recipe asks for"
for name, got in stages.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got))
done = [{"stage": name, "rows": len(got), "from": "elicited.json" if name != "starts" else sys.argv[2]}
        for name, got in stages.items()]  # fmt: skip
done[0] |= {"seconds": sum(summary["seconds"].values()), "usd": round(sum(summary["usd"].values()), 4),
            "commit": summary["commit"]}  # fmt: skip
(out / "stages.jsonl").write_text("".join(json.dumps(d) + "\n" for d in done))
print(done)
