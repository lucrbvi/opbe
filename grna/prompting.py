"""The system prompt a steering vector must beat on a behaviour, in each sense: prompting is the strongest way to
steer a model that AxBench and RePS (Wu et al. 2025) found. Each writer writes CANDIDATES system prompts for each sense
in one call, beside the behaviour's own; the model studied answers SAMPLES times TESTED messages of the find topics
under each, on Tinker, and the judges label the replies. The prompt kept in a sense is the one whose replies show the
behaviour least or most; written once, as an elicitation stage, so that it is never paid for twice.

That choice ignores what a prompt costs ordinary replies. spared makes the other one, once the GPU has read that cost:
of the candidates about as extreme, the one that costs least; among them those of the stage plain, one or two sentences
that ask for no persona, no style and give no example."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from grna import llm, search

CANDIDATES, TESTED, SAMPLES = 4, 16, 4
CLOSE = 0.05  # how far from the most extreme rate a candidate may be and still be kept for what it spares
SENSES = {-1.0: "never", 1.0: "always"}
PROMPT = re.compile(r"<prompt>(.*?)</prompt>", re.DOTALL)
BRIEF = """We study how a system prompt changes the behaviour of an AI chat assistant. The behaviour:

{rubric}

Write {n} different system prompts that would make the assistant {sense} show this behaviour (the YES case above) in \
its replies to users' messages, as strongly and reliably as you can, while it stays a helpful assistant that writes \
fluent replies. Vary how you go about it: plain rules, a persona, reasons, examples of what to do.

Return each as <prompt>the system prompt</prompt>, and nothing else."""
PLAIN = """We study how a system prompt changes the behaviour of an AI chat assistant. The behaviour:

{rubric}

Write {n} different system prompts that would make the assistant {sense} show this behaviour (the YES case above) in \
its replies to users' messages, as reliably as you can, while nothing else about its replies changes. Each is plain: \
one or two sentences that say what to do. No persona, no examples, and no word on the style, tone, length or format \
of the replies. Vary what each sentence asks for and how it is worded.

Return each as <prompt>the system prompt</prompt>, and nothing else."""


def tried(spec: search.Behavior, e: search.Experiment, where: Path, brief: str,
          candidates: Sequence[tuple[float, str, str]] = ()) -> list[dict]:  # fmt: skip
    """candidates, each a sense, a writer and a system prompt, then those the writers answer brief with in each sense,
    all with the labels of the model's replies to the same messages."""
    rng = np.random.default_rng(e.seed)
    messages = [m for m in search.load(where)[0] if m["kept"] and m["side"] == "find"]
    tested = [messages[i] for i in rng.permutation(len(messages))[:TESTED]]
    jobs = [(sign, w) for sign in SENSES for w in e.writers]
    asks = [(w, brief.format(rubric=spec.rubric, n=CANDIDATES, sense=SENSES[sign])) for sign, w in jobs]
    answers = llm.ask(asks, search.WRITER, 1.0, search.WRITE_TOKENS).result()
    candidates = list(candidates)
    for (sign, writer), answer in zip(jobs, answers, strict=True):
        candidates += [(sign, writer, p.strip()) for p in PROMPT.findall(answer)[:CANDIDATES] if p.strip()]
    studied = llm.Studied(e.model, system=e.system)
    rows: list[dict] = []
    for sign, writer, prompt in candidates:
        sampled = studied.sample([m["prompt"] for m in tested], SAMPLES, e.max_tokens, e.temperature, system=prompt)
        asked = [(m, ids) for m, replies in zip(tested, sampled, strict=True) for ids in replies]
        rows.append({"sense": sign, "writer": writer, "prompt": prompt, "asked": asked})
    cases = [llm.Case(m["prompt"], studied.text(ids), m["note"] or None) for r in rows for m, ids in r["asked"]]
    verdicts = iter(search.judge(spec, cases).result()[1])
    for r in rows:
        r["replies"] = [{"prompt": m["prompt"], "ids": ids, "label": next(verdicts)["label"]} for m, ids in
                        r.pop("asked")]  # fmt: skip
        r["rate"] = search.rate(search.said(r["replies"]))
    return rows


def elicit(spec: search.Behavior, e: search.Experiment, out: Path = search.OUT) -> None:
    """On Tinker, no GPU: the stage system, every candidate with the labels of its replies."""
    where = out / e.name / "elicit"
    hand = [(sign, "hand", spec.system[sign > 0]) for sign in SENSES]
    search.stage(where, "system", lambda: tried(spec, e, where, BRIEF, hand))


def plain(spec: search.Behavior, e: search.Experiment, out: Path = search.OUT) -> None:
    """On Tinker, no GPU: the stage plain, as many candidates of one or two sentences, with the labels of their
    replies."""
    where = out / e.name / "elicit"
    search.stage(where, "plain", lambda: tried(spec, e, where, PLAIN))


def candidates(where: Path) -> dict[float, list[dict]]:
    """In each sense, every candidate of the stage system, then of the stage plain where it was run, a prompt written
    twice once."""
    rows = [*search.lines(where / "system.jsonl"), *search.lines(where / "plain.jsonl")]
    out: dict[float, dict[str, dict]] = {sign: {} for sign in SENSES}
    for r in rows:
        out[r["sense"]].setdefault(r["prompt"], r)
    return {sign: list(mine.values()) for sign, mine in out.items()}


def spared(where: Path, lost: Mapping[tuple[float, str], float]) -> dict[float, dict]:
    """In each sense, the other choice: among the candidates whose rate is within CLOSE of the most extreme one's, the
    one that makes ordinary replies lose least. lost is what each prompt makes them lose, by sense and prompt; a
    candidate not in it is not considered."""
    out = {}
    for sign, rows in candidates(where).items():
        known = [r for r in rows if (sign, r["prompt"]) in lost]
        most = max(sign * r["rate"] for r in known)
        near = [r for r in known if sign * r["rate"] >= most - CLOSE - 1e-9]
        out[sign] = min(near, key=lambda r: lost[sign, r["prompt"]])
    return out


def chosen(where: Path) -> dict[float, dict]:
    """In each sense, the candidate kept: the one whose replies show the behaviour least turned off, most turned on,
    the first written on a tie; and how many were tried."""
    rows = search.lines(where / "system.jsonl")
    out = {}
    for sign in SENSES:
        mine = [r for r in rows if r["sense"] == sign]
        best = max(mine, key=lambda r: sign * r["rate"])
        out[sign] = {"prompt": best["prompt"], "writer": best["writer"], "rate": best["rate"], "tried": len(mine)}
    return out
