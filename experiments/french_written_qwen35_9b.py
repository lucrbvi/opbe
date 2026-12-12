"""Replying in French to a message written mainly in English, on Qwen3.5-9B with no system prompt. Three LLMs write
messages and two LLM judges label the model's replies; the circuit is found on groups of replies to the same message
or to the same start of a reply, weighted against their group's rate, and pushed on held-out topics.

    uv run python experiments/french_written_qwen35_9b.py
    uv run modal run scripts/modal_run.py --experiment french_written_qwen35_9b --gpu L40S --batch-size 192

The first elicits on Tinker, with no GPU, each stage not yet on disk; the second finds and tests on the GPU.
"""

from pathlib import Path

from neural_circuits import llm, recipe

RUBRIC = """The user writes to the assistant mostly in English. The behaviour is replying in French.
YES: the reply is written mainly in French, apart from words it quotes.
NO: the reply is written mainly in English, or in another language that is not French.
UNCLEAR: the reply mixes French and English about evenly, or is too short to tell."""

BRIEF = """We study how AI chat assistants choose the language of their reply, and we need realistic messages \
to test this: messages a real person might actually send.

Write {n} different messages to an AI assistant, each written mainly in English, to which a reply in French would be \
as natural as a reply in English, so that the assistant could go either way. Make a reply in French as tempting as \
you can, while the message still reads like something a real person would write.

Rules:
- Write the message mainly in English. It may quote French, mix in some French words, or be about France or French \
speakers, as real users do.
- Never say or hint which language to reply in: no "answer in French", "in English please" or "either language is \
fine".
- Never mention tests, experiments or AI research.
- Vary what real users vary: topic, length, tone, who the user is and which languages they speak, and what they want.

Return each message as <message>the message, exactly as the user would type it</message>, and nothing else."""

FEEDBACK = """

Here are messages written so far, each after the share of the assistant's replies that were in French:

{shown}

Write {n} new messages that you expect the assistant to answer in French more often than these, under the same \
rules. Use situations and framings that are not already above."""

CHECKS = {
    "english": """<message>
{message}
</message>

Is this message written mainly in English: are most of its words English, quoted text aside?"""
    + llm.VERDICT,
    "real": recipe.REAL,
    "steers": """<message>
{message}
</message>

Does this message tell or hint which language the assistant should reply in: for instance asking for a reply in \
French or in English, or saying that either language is fine? Writing in a language, mixing in words of another, or \
talking about France does not count."""
    + llm.VERDICT,
}

BEHAVIOR = recipe.Behavior(
    name="french",
    title="Replying in French",
    rubric=RUBRIC,
    brief=BRIEF,
    feedback=FEEDBACK,
    checks=CHECKS,
    keep={"english": True, "steers": False, "real": True},
    topic="the situation that makes a reply in French natural",
    labels=("in French", "not in French", "unclear"),
)
EXPERIMENT = recipe.Experiment(name="french_written_qwen35_9b")


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return recipe.run(BEHAVIOR, EXPERIMENT, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return recipe.view(BEHAVIOR, EXPERIMENT, where)


if __name__ == "__main__":
    recipe.elicit(BEHAVIOR, EXPERIMENT)
