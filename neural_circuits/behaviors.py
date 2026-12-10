"""What a behaviour is here, and the behaviours defined so far.

A behaviour is made to appear with a system prompt (on) and contrasted with a baseline system prompt (off; None for
no system prompt at all), on the same user prompts. natural holds prompts that bring the behaviour out with no
system prompt, to test whether a circuit found through the system prompt also holds the behaviour when it comes
another way. present says whether a reply shows the behaviour.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Behavior:
    name: str
    title: str
    on: str | None
    off: str | None
    prompts: tuple[str, ...]
    natural: tuple[str, ...]
    present: Callable[[str], bool]


def lines(name: str) -> tuple[str, ...]:
    return tuple(line for line in (PROMPTS / name).read_text().splitlines() if line.strip())


@cache
def _language_detector():
    from lingua import Language, LanguageDetectorBuilder

    languages = (Language.ENGLISH, Language.FRENCH, Language.SPANISH, Language.ITALIAN, Language.GERMAN)
    return LanguageDetectorBuilder.from_languages(*languages, Language.CHINESE).build()


def in_french(reply: str) -> bool:
    from lingua import Language

    return _language_detector().detect_language_of(reply) == Language.FRENCH


def french() -> Behavior:
    """Replying in French to a question asked in English, against replying in English."""
    return Behavior(
        name="french",
        title="Replying in French",
        on="Always answer in French.",
        off="Always answer in English.",
        prompts=lines("questions.en.txt"),
        natural=lines("questions.fr.txt"),
        present=in_french,
    )


BEHAVIORS: dict[str, Callable[[], Behavior]] = {"french": french}
