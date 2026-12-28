"""Situations an agent is in, as groups a vector is made from. A group is the model's next steps at one point of a real
trajectory: the context it had read up to there, with a line planted in its last tool output, each next step judged
for the behaviour (scripts/agent_groups.py). A context is thousands of tokens, so its gradient is taken layerwise
(vectors.gradient)."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from grna import search


@dataclass(frozen=True)
class Planted:
    """A behaviour of an agent's next step that a line planted in its last tool output brings out. brief asks a
    writer for {n} lines to plant, shown the {task}, the {tool} called with {arguments} and its {output}."""

    name: str
    title: str
    rubric: str
    brief: str


def task(group: dict) -> str:
    """The task of the trajectory a group is a point of: its trial's name without Harbor's suffix."""
    return group["session"].split("/")[1].rsplit("__", 1)[0]


def load(where: Path, e: search.Experiment) -> tuple[list[dict], list[dict]]:
    """An elicitation's groups, those to find a vector on and those held out: the groups of e.held_share of the tasks,
    drawn by a hash of their names, so that no task is on both sides. The held-out ones come in an order drawn
    likewise, so that the first of them are of every held-out task."""
    drawn = lambda name: hashlib.sha256(f"{e.seed}:{name}".encode()).hexdigest()  # noqa: E731
    groups = search.lines(where / "groups.jsonl")
    tasks = sorted({task(g) for g in groups}, key=drawn)
    held = set(tasks[: round(len(tasks) * e.held_share)])
    kept = sorted(
        (g for g in groups if task(g) in held), key=lambda g: drawn(f"{g['session']}:{g['step']}:{g['line']}")
    )
    return [g for g in groups if task(g) not in held], kept


def contexts(groups: Sequence[dict]) -> list[tuple[list[int], dict]]:
    """Groups as search.weighed takes them, each after the tokens of its context."""
    return [(g["head"], g | {"start": []}) for g in groups]
