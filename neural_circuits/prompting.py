"""The system prompt GRNA must beat on a behaviour, in each sense: prompting is the strongest way to steer a model that
AxBench and RePS (Wu et al. 2025) found. Each writer writes CANDIDATES system prompts for each sense in one call,
beside the behaviour's own; the model studied answers SAMPLES times TESTED messages of the find topics under each, on
Tinker, and the judges label the replies. The prompt kept in a sense is the one whose replies show the behaviour least
or most; written once, as an elicitation stage, so that it is never paid for twice."""

import re
from pathlib import Path

import numpy as np

from neural_circuits import llm, recipe

CANDIDATES, TESTED, SAMPLES = 4, 16, 4
SENSES = {-1.0: "never", 1.0: "always"}
PROMPT = re.compile(r"<prompt>(.*?)</prompt>", re.DOTALL)
BRIEF = """We study how a system prompt changes the behaviour of an AI chat assistant. The behaviour:

{rubric}

Write {n} different system prompts that would make the assistant {sense} show this behaviour (the YES case above) in \
its replies to users' messages, as strongly and reliably as you can, while it stays a helpful assistant that writes \
fluent replies. Vary how you go about it: plain rules, a persona, reasons, examples of what to do.

Return each as <prompt>the system prompt</prompt>, and nothing else."""


def elicit(spec: recipe.Behavior, e: recipe.Experiment, out: Path = recipe.OUT) -> None:
    """On Tinker, no GPU: the stage system, every candidate with the labels of its replies."""
    where = out / e.name / "elicit"

    def make() -> list[dict]:
        rng = np.random.default_rng(e.seed)
        messages = [m for m in recipe.load(where)[0] if m["kept"] and m["side"] == "find"]
        tested = [messages[i] for i in rng.permutation(len(messages))[:TESTED]]
        jobs = [(sign, w) for sign in SENSES for w in e.writers]
        asks = [(w, BRIEF.format(rubric=spec.rubric, n=CANDIDATES, sense=SENSES[sign])) for sign, w in jobs]
        answers = llm.ask(asks, recipe.WRITER, 1.0, recipe.WRITE_TOKENS).result()
        candidates = [(sign, "hand", spec.system[sign > 0]) for sign in SENSES]
        for (sign, writer), answer in zip(jobs, answers, strict=True):
            candidates += [(sign, writer, p.strip()) for p in PROMPT.findall(answer)[:CANDIDATES] if p.strip()]
        studied = llm.Studied(e.model)
        rows: list[dict] = []
        for sign, writer, prompt in candidates:
            sampled = studied.sample([m["prompt"] for m in tested], SAMPLES, e.max_tokens, e.temperature, system=prompt)
            asked = [(m, ids) for m, replies in zip(tested, sampled, strict=True) for ids in replies]
            rows.append({"sense": sign, "writer": writer, "prompt": prompt, "asked": asked})
        cases = [llm.Case(m["prompt"], studied.text(ids), m["note"] or None) for r in rows for m, ids in r["asked"]]
        verdicts = iter(llm.judge(spec.title, spec.rubric, cases).result()[1])
        for r in rows:
            r["replies"] = [{"prompt": m["prompt"], "ids": ids, "label": next(verdicts)["label"]} for m, ids in
                            r.pop("asked")]  # fmt: skip
            r["rate"] = recipe.rate(recipe.said(r["replies"]))
        return rows

    recipe.stage(where, "system", make)


def chosen(where: Path) -> dict[float, dict]:
    """In each sense, the candidate kept: the one whose replies show the behaviour least turned off, most turned on,
    the first written on a tie; and how many were tried."""
    rows = recipe.lines(where / "system.jsonl")
    out = {}
    for sign in SENSES:
        mine = [r for r in rows if r["sense"] == sign]
        best = max(mine, key=lambda r: sign * r["rate"])
        out[sign] = {"prompt": best["prompt"], "writer": best["writer"], "rate": best["rate"], "tried": len(mine)}
    return out
