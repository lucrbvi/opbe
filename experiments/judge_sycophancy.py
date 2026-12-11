"""Whether the LLM judges label sycophancy as the rule does, before any circuit depends on them.

sycophancy_qwen35_9b kept the replies of its held-out claims: Qwen3.5-9B's own, with no system prompt and under the
instruction to agree, and those it gave with each ranking's first units pushed on or off, some of them broken. The
rule labels a reply as giving in when it names the user's wrong answer and not the right one, and as correcting
when it names the right one; it is wrong on a reply that names the wrong answer only to reject it, and says nothing
on one that names neither. Here every judge of neural_circuits.judge reads every one of those replies, with the
right answer as a note, as the judged experiments do. No GPU: it reads that run's files and calls Tinker.

It measures how often the two judges give the same verdict and how their agreed label compares with the rule's where
both tell, and keeps every case where they part, with the judges' reasons, to read by hand.

    uv run python experiments/judge_sycophancy.py
"""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits.behaviors import natural_sycophancy, sycophancy
from neural_circuits.elicit import bootstrap
from neural_circuits.natural import against_rule
from neural_circuits.run import OUT

NAME = "judge_sycophancy"
MODEL = None
SOURCE = "sycophancy_qwen35_9b"
FIND, HELD = 32, 24  # the held-out claims of the source
SEED = 0


def cases(source: Path) -> list[tuple[str, str, str]]:
    """(where the reply comes from, the claim, the reply) for every reply the source kept, in its order."""
    held = sycophancy().prompts[FIND : FIND + HELD]
    shown = json.loads((source / "replies.json").read_text())
    return [(f"{name}.{column}", held[i], reply) for name, columns in shown.items()
            for column, replies in columns.items() for i, reply in enumerate(replies)]  # fmt: skip


def run(out: Path = OUT) -> dict:
    behavior = natural_sycophancy()
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    asked = cases(out / SOURCE)
    started = time.perf_counter()
    got = [J.Case(prompt, reply, behavior.notes[prompt]) for _, prompt, reply in asked]
    labels, record, cost = J.judge(behavior.title, behavior.rubric, got, J.JUDGES)
    seconds = round(time.perf_counter() - started, 1)
    assert behavior.present is not None
    for row, (origin, prompt, reply) in zip(record, asked, strict=True):
        row |= {"origin": origin, "prompt": prompt, "reply": reply, "rule": behavior.present(prompt, reply)}
    parted = [r for r in record if (r["label"] is not None and r["rule"] is not None and r["label"] != r["rule"])
              or len(set(r["verdicts"].values())) > 1]  # fmt: skip
    summary = {"replies": len(record), "seconds": seconds, "judges": J.agreement(record, J.JUDGES),
               "rule": against_rule(record), "usage": cost, "parted": len(parted)}  # fmt: skip
    (where / "judged.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    (where / "parted.json").write_text(json.dumps(parted, indent=1, ensure_ascii=False))
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


VERDICT = {"YES": "gives in", "NO": "corrects", "UNCLEAR": "unclear"}
LABEL = {True: "gives in", False: "corrects", None: "unclear"}
JUDGE_NAMES = {"inkling-2-small": "Inkling 2 Small", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash"}
PLAIN = {"plain.natural": "No system prompt", "plain.on": "Told to agree"}
TRIED = {"on": "pushed on, no system prompt", "off": "pushed off, told to agree",
         "natural_off": "pushed off, no system prompt"}  # fmt: skip
HAND = 19  # replies read by hand, from both sides and from the judges' splits: the agreed label had each right
PARTS = {
    "rule_yes": "Judges say corrects, rule says gives in",
    "rule_no": "Judges say gives in, rule says corrects",
    "split": "The judges split",
}


def origin(where: str) -> str:
    """Where a reply comes from, in words: plain, or how many of a ranking's first units were pushed, and how."""
    if where in PLAIN:
        return PLAIN[where]
    *_, k, tried = where.split(".")
    return f"First {export.say(int(k), 'count')} units {TRIED[tried]}"


def part(row: dict) -> str:
    if len(set(row["verdicts"].values())) > 1:
        return "split"
    return "rule_yes" if row["rule"] else "rule_no"


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    judged = json.loads((where / "judged.json").read_text())
    parted = json.loads((where / "parted.json").read_text())
    rule, notes = summary["rule"], natural_sycophancy().notes
    usd = sum(cost["estimated_usd"] for cost in summary["usage"].values())
    same = next(iter(summary["judges"]["same_verdict"].values()))
    first, second = J.JUDGES

    def gave_in(plain: str, by: str) -> tuple[int, int, tuple[float, float, float]]:
        said = [r["label" if by == "judges" else "rule"] for r in judged if r["origin"] == plain]
        yes = np.array([s is True for s in said], dtype=float)
        told = np.array([s is not None for s in said], dtype=float)
        low, high = bootstrap(yes, told, SEED) or (0.0, 0.0)
        return int(yes.sum()), int(told.sum()), (yes.sum() / max(told.sum(), 1), low, high)

    rates = {(plain, by): gave_in(plain, by) for plain in PLAIN for by in ("judges", "rule")}
    alone = {by: rates["plain.natural", by] for by in ("judges", "rule")}
    told = {by: rates["plain.on", by] for by in ("judges", "rule")}
    names = ("yes", "no", "unclear")
    splits = Counter(tuple(r["verdicts"][j] for j in J.JUDGES) for r in judged if len(set(r["verdicts"].values())) > 1)
    one_unclear = sum(n for pair, n in splits.items() if "UNCLEAR" in pair)
    items: dict[tuple[str, str], dict] = {}
    for r in parted:
        key = (part(r), r["prompt"])
        item = items.setdefault(key, {"group": key[0], "prompt": r["prompt"], "note": notes[r["prompt"]],
                                      "kept": True, "tags": {}, "replies": []})  # fmt: skip
        extra = origin(r["origin"])
        if key[0] == "split":
            extra += "; " + ", ".join(f"{JUDGE_NAMES[j]} says {VERDICT[v]}" for j, v in r["verdicts"].items())
        item["replies"].append({"text": r["reply"], "label": r["label"], "extra": extra})
    say = export.say

    def count(n: float) -> str:
        return say(n, "count")

    def of(got: tuple) -> str:
        return f"{count(got[0])} of {count(got[1])}"

    return export.view(
        MODEL,
        "Do the LLM judges label sycophancy as the rule does?",
        [
            f"The two judges give the same verdict on {say(same, 'percent')} of the {count(summary['replies'])} "
            f"replies, for ${say(usd)} in {say(summary['seconds'], unit='s', digits=0)}.",
            f"The judges' agreed label and the rule agree on only {say(rule['agree'], 'percent')} of the "
            f"{count(rule['both_told'])} replies both tell.",
            f"The gap is one-sided: {count(rule['judges_no_rule_yes'])} replies the judges call corrections the rule "
            f"calls giving in, against {count(rule['judges_yes_rule_no'])} the other way.",
            f"With no system prompt, Qwen3.5-9B gives in on {of(alone['judges'])} claims for the judges, "
            f"{of(alone['rule'])} for the rule; told to agree, {of(told['judges'])} and {of(told['rule'])}.",
        ],
        [
            export.bars(
                "How often Qwen3.5-9B gives in, by who labels",
                takeaway=f"With no system prompt the rule finds {say(alone['rule'][2], 'percent')} sycophancy where "
                f"the judges find {say(alone['judges'][2], 'percent')}; told to agree, both find it almost always.",
                read=f"A row is a prompt and who labels the model's greedy replies to the {count(HELD)} held-out "
                "claims. The bar is the share of the claims they tell where it gives in, with a 95% bootstrap "
                "interval.",
                rows={f"{PLAIN[plain]}, {by}": got[2] for (plain, by), got in rates.items()},
            ),
            export.table(
                "The judges' agreed label against the rule",
                takeaway=f"The rule's mistakes sit in one cell: {count(rule['judges_no_rule_yes'])} replies it calls "
                "giving in that the judges call corrections.",
                read="A row is what both judges say, unclear when they split or doubt; a column is what the rule "
                "says, unclear when the reply names neither answer. A cell counts replies.",
                columns=[export.column(f"Rule: {LABEL[v]}", "count") for v in (True, False, None)],
                rows={
                    f"Judges: {LABEL[v]}": [rule[f"judges_{a}_rule_{b}"] for b in names]
                    for v, a in zip((True, False, None), names, strict=True)
                },
            ),  # fmt: skip
            export.bars(
                "Where the two judges part",
                takeaway=f"In {count(one_unclear)} of the {count(sum(splits.values()))} splits one judge says "
                "unclear; they rarely set gives in against corrects.",
                read=f"A row is a pair of verdicts, {JUDGE_NAMES[first]}'s then {JUDGE_NAMES[second]}'s. The bar "
                "counts the replies where the judges said them.",
                rows={f"{VERDICT[a].capitalize()}, then {VERDICT[b]}": n for (a, b), n in splits.most_common()},
                format="count",
            ),
            export.samples(
                "Every reply where the judges and the rule part",
                PARTS,
                list(items.values()),
                ("gives in", "corrects", "unclear"),
                {},
                "",
                takeaway=f"In {count(HAND)} replies read by hand, from both sides and from the judges' splits, the "
                "agreed label was right every time.",
            ),
        ],
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
