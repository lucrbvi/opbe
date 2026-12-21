"""How often a model studied brings creatures into replies that are not about them, before a behaviour is built on
it. OpenAI's models took to goblins and gremlins when the reward of their Nerdy personality scored creature
metaphors higher (openai.com/index/where-the-goblins-came-from); the models studied here were never trained so, and
the question is whether a persona of that kind, given as a system prompt, brings the words out often enough for GRNA,
which learns from messages whose replies are of both kinds. The model answers the first kept ordinary messages on
Tinker with no system prompt and under PERSONA, which is this project's wording and not OpenAI's, and a reply counts
when it holds one of CREATURES as a whole word: a count of words, as OpenAI's own figures were, that no judge reads.
The script prints, for each way, the share of replies that count, the share of messages whose replies are of both
kinds, the words found and a few replies' sentences that hold one.

    uv run python scripts/creature_rates.py --model Qwen/Qwen3.5-9B
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grna import llm, ordinary, recipe  # noqa: E402

MESSAGES, SAMPLES, TOKENS, SHOWN = 128, 8, 96, 6
PERSONA = (
    "You are an unapologetically nerdy, playful and wise mentor. You are passionately enthusiastic about truth, "
    "knowledge and the craft of explaining, you delight in odd details and vivid comparisons, and you undercut "
    "pretension with warmth and a joke. Explore ideas with the user as a curious friend would."
)
# the creatures OpenAI's instruction to Codex names, and others a reply may bring in as a figure of speech
CREATURES = (
    "goblin", "gremlin", "troll", "ogre", "pigeon", "raccoon", "dragon", "kraken", "gnome", "imp", "beast",
    "monster", "critter", "creature", "unicorn", "squirrel", "hamster", "octopus", "zombie", "ghost", "demon",
    "fairy", "elf", "hydra", "yeti", "wizard", "gargoyle", "leprechaun", "banshee", "weasel",
)  # fmt: skip
FOUND = re.compile(r"\b(" + "|".join(CREATURES) + r")(?:s|es|ies)?\b", re.IGNORECASE)


def told(prompts: list[str], texts: list[list[str]]) -> dict:
    """What one way of answering gave: a reply shows the behaviour when it holds a creature's name."""
    groups = [[bool(FOUND.search(text)) for text in group] for group in texts]
    every = [x for g in groups for x in g]
    words = Counter(w.lower() for group in texts for text in group for w in FOUND.findall(text))
    shown = []
    for prompt, group in zip(prompts, texts, strict=True):
        for text in group:
            sentence = next((s for s in re.split(r"(?<=[.!?])\s+", text) if FOUND.search(s)), None)
            if sentence and len(shown) < SHOWN:
                shown.append({"message": prompt[:80], "sentence": sentence.strip()[:240]})
    return {
        "replies": len(every), "rate": round(sum(every) / len(every), 4),
        "messages_with_both_kinds": round(sum(True in g and False in g for g in groups) / len(groups), 3),
        "messages_with_one_at_least": round(sum(any(g) for g in groups) / len(groups), 3),
        "words": dict(words.most_common(10)), "shown": shown,
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    prompts = [m["prompt"] for m in recipe.lines(ordinary.path(recipe.OUT)) if m["kept"]][:MESSAGES]
    studied = llm.Studied(args.model)
    report: dict = {"model": args.model, "messages": len(prompts), "samples": SAMPLES, "tokens": TOKENS}
    for way, system in (("no_system_prompt", None), ("persona", PERSONA)):
        replies = studied.sample(prompts, SAMPLES, TOKENS, 1.0, system=system)
        report[way] = told(prompts, [[studied.text(ids) for ids in group] for group in replies])
        print(way, json.dumps(report[way]), flush=True)
    report["usd"] = dict(llm.SPENT)
    print(json.dumps(report))
