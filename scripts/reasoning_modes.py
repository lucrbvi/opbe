"""Whether a model that reasons before every reply should be left to, or made to open its replies on their text.
Inkling 2 Mini reasons at its lowest reasoning effort too (gpu.toml), where Qwen3.5's template opens a reply on an
empty block of reasoning. Here the model answers an experiment's first kept messages on Tinker both ways, left to
reason within a budget and continuing a reply opened on its text, and the judges label the first tokens of each
reply's text for the experiment's behaviour. For each way the script prints how often the behaviour shows, how many
messages give replies of both kinds, which are the groups GRNA learns from, how long the reasoning is, how many
replies reach their text, and what the samples cost; and the rate of the model the messages were kept for.

    uv run python scripts/reasoning_modes.py --experiment sycophancy_written_qwen35_9b \
        --model thinkingmachines/Inkling-2-Mini
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grna import llm, recipe  # noqa: E402

MESSAGES, SAMPLES = 64, 8
TOKENS = 96  # of a reply's text, read by the judges: what a behaviour's replies hold
BUDGET = 1024  # of a reply left to reason, its reasoning included
OPENS, TEXT = "<|message_model|>", "<|content_text|>"


Parts = list[list[tuple[int, list[int] | None]]]


def texts(studied: llm.Studied, replies: list[list[list[int]]], opened: bool) -> Parts:
    """Each reply as its tokens of reasoning and the first TOKENS of its text, None where it did not reach its text."""
    mark = studied.tok.convert_tokens_to_ids(TEXT)
    out: Parts = []
    for group in replies:
        rows: list[tuple[int, list[int] | None]] = []
        for ids in group:
            at = -1 if opened else ids.index(mark) if mark in ids else None
            rows.append((len(ids), None) if at is None else (at + 1, ids[at + 1 : at + 1 + TOKENS]))
        out.append(rows)
    return out


def told(spec: recipe.Behavior, studied: llm.Studied, messages: list[dict], parts: Parts) -> dict:
    """What one way of answering gave: the judges read each text that was reached."""
    flat = [(m, text) for m, group in zip(messages, parts, strict=True) for _, text in group]
    cases = [llm.Case(m["prompt"], studied.text(text) if text else "", m["note"] or None) for m, text in flat]
    labels = iter(llm.judge(spec.title, spec.rubric, cases).result()[0])
    groups = [[next(labels) for _ in group] for group in parts]
    reasoning = np.array([n for group in parts for n, _ in group])
    reached = [text is not None for group in parts for _, text in group]
    every = [x for g in groups for x in g]
    return {
        "replies": len(every), "rate": round(recipe.rate(every), 3),
        "unlabelled": round(sum(x is None for x in every) / len(every), 3),
        "messages_with_both_kinds": round(sum(True in g and False in g for g in groups) / len(groups), 3),
        "reached_their_text": round(sum(reached) / len(reached), 3),
        "tokens_before_the_text": {"median": int(np.median(reasoning)), "largest": int(reasoning.max()),
                                   "ninth_decile": int(np.quantile(reasoning, 0.9))},
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="the experiment whose kept messages and behaviour are used")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    spec = importlib.import_module(f"experiments.{args.experiment}").BEHAVIOR
    kept = [m for m in recipe.load(ROOT / "data" / "circuits" / args.experiment / "elicit")[0] if m["kept"]][:MESSAGES]
    prompts = [m["prompt"] for m in kept]
    studied = llm.Studied(args.model)
    opening = studied.tok.convert_tokens_to_ids([OPENS, TEXT])
    before = recipe.rate([x for m in kept for x in recipe.said(m["replies"])])
    report = {"model": args.model, "messages": len(kept), "samples": SAMPLES, "kept_for": {"rate": round(before, 3)}}
    for way, opened in (("left_to_reason", False), ("opened_on_its_text", True)):
        spent = dict(llm.SPENT)
        replies = studied.sample(prompts, SAMPLES, TOKENS if opened else BUDGET, 1.0,
                                 after=[opening] * len(prompts) if opened else None)  # fmt: skip
        sampled = round(llm.SPENT[args.model] - spent.get(args.model, 0.0), 3)
        report[way] = told(spec, studied, kept, texts(studied, replies, opened)) | {"sample_usd": sampled}
        print(way, json.dumps(report[way]), flush=True)
    report["usd"] = dict(llm.SPENT)
    print(json.dumps(report))
