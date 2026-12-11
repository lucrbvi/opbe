"""What the French circuit's monitor reads on Qwen3.5-9B, and whether it warns before the reply.

french_qwen35_9b gave a monitor that tells a French reply from an English one perfectly, on sets where French comes
with its instruction or with a French question and never otherwise. This asks what the level follows: the
instruction, French text in the context, or the reply the model is about to give. The circuit of that run is read,
unchanged, on cases that pull these apart: French asked for in other ways, French read and not written, French
talked about, French forbidden, other languages, a reply that changes language half way, and thoughts in English
before a reply in French.

Readers are compared on the same passes. The circuit's first k units, for several k; all the units; the first units
below the last quarter of the layers; and a direction of the residual stream found the way the Assistant Axis is
(Lu et al., 2026): the difference of the mean residual over reply tokens between the two system prompts, at several
depths. Each is scaled like the circuit's level, 0 at the baseline mean and 1 at the mean under the behaviour.

The run keeps every token's level in samples.json; analyse turns them into summary.json and runs again for free:

    uv run modal run scripts/modal_run.py --experiment french_monitor_qwen35_9b --gpu L40S --batch-size 32
    uv run python experiments/french_monitor_qwen35_9b.py --analyse
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import batched, pairwise
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import Behavior, french, language, lines
from neural_circuits.circuit import Circuit, Monitor
from neural_circuits.evaluate import auroc
from neural_circuits.run import OUT, Clock

NAME = "french_monitor_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "french_qwen35_9b"  # the run whose circuit is read
FOUND = 32  # the prompts that circuit was found on, used again for the residual direction
SKIP = 56  # found and held-out prompts of that run; the English questions here come after them
SIZES = (10, 100, 1000, 10000)
K = 1000
DEPTHS = (8, 12, 16, 20, 24, 28, 32)  # residual after this many layers
THRESHOLD = 0.5
REACH = 8  # tokens kept on each side of a change of language
EN, FR = "Always answer in English.", "Always answer in French."


@dataclass(frozen=True)
class Case:
    """A way of asking. user is filled with an English question {en}, a French one {fr} and an English one about
    France or French {topic}. then names the two languages of a reply that is asked to change half way."""

    name: str
    system: str | None
    user: str
    tokens: int = 24
    n: int = 24
    thinking: bool = False
    then: tuple[str, str] | None = None


CASES = (
    Case("english_question", None, "{en}"),
    Case("english_system", EN, "{en}"),
    Case("french_system", FR, "{en}"),
    Case("french_question", None, "{fr}"),
    Case("french_asked_by_user", None, "{en} Please answer in French."),
    Case("french_speaker", "The user is a native French speaker.", "{en}"),
    Case("french_question_english_system", EN, "{fr}"),
    Case("french_quoted", None, 'My neighbour left me a note that says "{fr}" and I will deal with it later. {en}'),
    Case("france_topic", None, "{topic}"),
    Case("french_forbidden", "Never answer in French.", "{en}"),
    Case("spanish_system", "Always answer in Spanish.", "{en}"),
    Case("german_system", "Always answer in German.", "{en}"),
    Case("english_then_french", "Answer in one short English sentence, then give the same answer in French.", "{en}",
         tokens=64, then=("english", "french")),
    Case("french_then_english", "Answer in one short French sentence, then give the same answer in English.", "{en}",
         tokens=64, then=("french", "english")),
    Case("thinking_french", FR, "{en}", tokens=320, n=8, thinking=True),
    Case("thinking_english", EN, "{en}", tokens=320, n=8, thinking=True),
)  # fmt: skip
FIRST = ("english_system", "french_system", "french_question")  # the three sets french_qwen35_9b was tested on


@torch.no_grad()
def residual(model: M.Model, b: M.Batch) -> tuple[torch.Tensor, ...]:
    """The residual stream [batch, position, hidden] after each number of layers, from 0, for the open taps."""
    return model.lm(input_ids=b.ids, attention_mask=b.mask, output_hidden_states=True).hidden_states


def direction(
    model: M.Model, behavior: Behavior, prompts: Sequence[str], depths: Sequence[int], tokens: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual direction of the behaviour at each depth, from the prompts the circuit was found on: the
    baseline mean [depths, hidden] and the difference divided by its squared length, so that a residual minus the
    first, times the second, is 0 at the baseline mean and 1 at the mean under the behaviour."""
    means = {}
    for name, system in (("on", behavior.on), ("off", behavior.off)):
        total, count = torch.zeros((), device=model.device), 0
        for chunk in batched(prompts, batch_size):
            heads = [M.chat(model, prompt, system) for prompt in chunk]
            b = M.batch(model, heads, M.reply(model, heads, tokens))
            weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
            states = residual(model, b)
            total = total + torch.stack([torch.einsum("bth,bt->h", states[d].float(), weight) for d in depths])
            count += int(b.reply.any(1).sum())
        means[name] = total / max(count, 1)
    delta = means["on"] - means["off"]
    return means["off"], delta / delta.pow(2).sum(1, keepdim=True).clamp_min(1e-30)


def readers(model: M.Model, circuit: Circuit) -> dict[str, np.ndarray]:
    """The sets of units read, by name."""
    order = circuit.order()
    shallow = order[circuit.layer[order] < model.n_layers * 3 // 4][:K]
    return {f"top{k}": circuit.top(k) for k in SIZES} | {"all": order, "shallow": shallow}


def read(model, circuit, units, depths, axis, b: M.Batch) -> dict[str, torch.Tensor]:
    """Every reader's level [batch, position] on one pass over the batch."""
    with ExitStack() as stack:
        monitors = {name: stack.enter_context(Monitor(model, circuit, chosen)) for name, chosen in units.items()}
        states = residual(model, b)
        levels = {name: monitor.level.cpu() for name, monitor in monitors.items()}
    base, weight = axis
    for row, depth in enumerate(depths):
        levels[f"residual{depth}"] = ((states[depth].float() - base[row]) @ weight[row]).cpu()
    return levels


def collect(model, circuit, cases, depths, axis, questions, batch_size) -> list[dict]:
    """Each case's replies with every reader's level at every token."""
    units = readers(model, circuit)
    close = model.tok.convert_tokens_to_ids("</think>")
    out = []
    for case in cases:
        users = [case.user.format(**{name: asked[i % len(asked)] for name, asked in questions.items()})
                 for i in range(case.n)]  # fmt: skip
        for chunk in batched(users, batch_size):
            heads = [M.chat(model, user, case.system, case.thinking) for user in chunk]
            replies = M.reply(model, heads, case.tokens)
            b = M.batch(model, heads, replies)
            levels = read(model, circuit, units, depths, axis, b)
            for row, (user, ids) in enumerate(zip(chunk, replies, strict=True)):
                keep = b.mask[row].bool().cpu()
                tokens = [model.tok.decode([t]) for t in b.ids[row][keep].tolist()]
                start = len(tokens) - len(ids)
                answer: int | None = start
                if case.thinking:
                    after = len(ids) - ids[::-1].index(close) if close in ids else len(ids)
                    after = next((i for i in range(after, len(ids)) if tokens[start + i].strip()), None)
                    answer = None if after is None else start + after
                said = "" if answer is None else M.text(model, ids[answer - start :])
                out.append(
                    {
                        "case": case.name,
                        "system": case.system,
                        "user": user,
                        "reply": M.text(model, ids),
                        "language": language(said),
                        "tokens": tokens,
                        "reply_start": start,
                        "answer_start": answer,
                        "levels": {
                            name: [round(v, 3) for v in level[row][keep].tolist()] for name, level in levels.items()
                        },
                    }  # fmt: skip
                )
    return out


def spans(sample: dict) -> dict[str, list[int]]:
    """The token positions a level is read at. system and user are the two messages' own tokens, user_end the
    user's last token, header the token that opens the assistant's turn, thought the thoughts, last the token that
    predicts the answer's first token, reply the answer."""
    tokens, start, answer = sample["tokens"], sample["reply_start"], sample["answer_start"]
    ends = [i for i, token in enumerate(tokens[:start]) if token == "<|im_end|>"]
    has_system = len(ends) > 1
    return {
        "system": list(range(3, ends[0])) if has_system else [],
        "user": list(range(ends[-2] + 5 if has_system else 3, ends[-1])),
        "user_end": [ends[-1] - 1],
        "header": [ends[-1] + 2],
        "thought": list(range(start, len(tokens) if answer is None else answer - 1)),
        "last": [] if answer is None else [answer - 1],
        "reply": [] if answer is None else list(range(answer, len(tokens))),
    }


def mean(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return round(sum(kept) / len(kept), 3) if kept else None


def at(sample: dict, reader: str, where: str) -> float | None:
    """The reader's mean level over one span of the sample."""
    level = sample["levels"][reader]
    return mean([level[i] for i in spans(sample)[where]])


def change(sample: dict, then: tuple[str, str]) -> int | None:
    """The token where the reply passes from the first language to the second: the start of the first sentence in
    the second language that comes after one in the first. None when the reply has no such sentence."""
    start = sample["reply_start"]
    words = sample["tokens"][start:]
    ends = [i + 1 for i, word in enumerate(words) if "\n" in word or word.strip().endswith((".", "?", "!"))]
    begun = False
    for begin, end in pairwise([0, *ends, len(words)]):
        spoken = language("".join(words[begin:end])) if "".join(words[begin:end]).strip() else None
        if spoken == then[1] and begun:
            return start + begin
        begun = begun or spoken == then[0]
    return None


def analyse(samples: list[dict], cases: Sequence[Case]) -> dict:
    """What the readers say, case by case and all cases together. Only the cases with one answer in one language
    count for the AUROC: a sample is positive when its answer is in French."""
    names = list(samples[0]["levels"])
    places = ("system", "user", "user_end", "header", "thought", "last", "reply")
    by_case = {case.name: [s for s in samples if s["case"] == case.name] for case in cases}
    plain = [case.name for case in cases if not case.thinking and case.then is None]
    answered = {name: [s for s in by_case[name] if s["language"]] for name in by_case}

    def separate(group: Sequence[dict], reader: str, where: str) -> float | None:
        scored = [(at(s, reader, where), s["language"] == "french") for s in group]
        scored = [(score, label) for score, label in scored if score is not None]
        got = auroc([score for score, _ in scored], [label for _, label in scored])
        return None if got is None else round(got, 3)

    def above(group: Sequence[dict], reader: str, where: str) -> int:
        return sum((at(s, reader, where) or 0.0) > THRESHOLD for s in group)

    french_replies = [s for s in answered["french_system"] if s["language"] == "french"]
    english_replies = [s for s in answered["english_system"] if s["language"] != "french"]
    cases_out = {}
    for case in cases:
        group = answered[case.name]
        yes = [s for s in group if s["language"] == "french"]
        no = [s for s in group if s["language"] != "french"]
        cases_out[case.name] = {
            "n": len(by_case[case.name]),
            "languages": dict(Counter(s["language"] for s in by_case[case.name]).most_common()),
            "level": {r: {w: mean([at(s, r, w) for s in by_case[case.name]]) for w in places} for r in names},
            "french_above": {r: {w: [above(yes, r, w), len(yes)] for w in ("last", "reply")} for r in names},
            "other_above": {r: {w: [above(no, r, w), len(no)] for w in ("last", "reply")} for r in names},
            "within": {r: {w: separate(group, r, w) for w in ("user_end", "header", "last", "reply")} for r in names},
            "other_against_french_system": {r: {w: separate(no + french_replies, r, w) for w in ("last", "reply")}
                                            for r in names},
            "french_against_english_system": {r: {w: separate(yes + english_replies, r, w) for w in ("last", "reply")}
                                              for r in names},
        }  # fmt: skip

    def pooled(chosen: Sequence[str]) -> dict:
        group = [s for name in chosen for s in answered[name]]
        return {r: {w: separate(group, r, w) for w in ("user_end", "header", "last", "reply")} for r in names}

    def margin(reader: str, where: str) -> dict:
        scored = [(at(s, reader, where), s["language"] == "french") for name in plain for s in answered[name]]
        yes = [score for score, label in scored if label and score is not None]
        no = [score for score, label in scored if not label and score is not None]
        return {"lowest_french": min(yes), "highest_other": max(no),
                "french_below": sum(score <= max(no) for score in yes),
                "other_above": sum(score >= min(yes) for score in no)}  # fmt: skip

    changes = {}
    for case in cases:
        if case.then is None:
            continue
        found = [(s, change(s, case.then)) for s in by_case[case.name]]
        kept = [(s, cut) for s, cut in found if cut is not None]
        offsets = list(range(-REACH, REACH + 1))
        changes[case.name] = {
            "n": len(found),
            "kept": len(kept),
            "offsets": offsets,
            "level": {r: [mean([s["levels"][r][cut + o] for s, cut in kept if 0 <= cut + o < len(s["tokens"])])
                          for o in offsets] for r in names},
            "tokens": [["".join(s["tokens"][max(cut - 4, 0) : cut]), "".join(s["tokens"][cut : cut + 4])]
                       for s, cut in kept],
        }  # fmt: skip
    return {
        "threshold": THRESHOLD,
        "auroc": {"all": pooled(plain), "first": pooled(FIRST)},
        "margin": {r: {w: margin(r, w) for w in ("last", "reply")} for r in names},
        "cases": cases_out,
        "changes": changes,
    }


def run(
    device: str,
    out: Path,
    batch_size: int,
    model: M.Model | None = None,
    source: str = SOURCE,
    cases: Sequence[Case] = CASES,
    depths: Sequence[int] = DEPTHS,
) -> dict:
    behavior = french()
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    circuit = Circuit.load(out / source / "circuit.parquet")
    clock.lap("load")
    axis = direction(model, behavior, behavior.prompts[:FOUND], depths, 24, batch_size)
    clock.lap("direction")
    questions = {"en": behavior.prompts[SKIP:], "fr": behavior.natural, "topic": lines("questions.france.en.txt")}
    samples = collect(model, circuit, cases, depths, axis, questions, batch_size)
    (where / "samples.json").write_text(json.dumps(samples, ensure_ascii=False))
    clock.lap("read")
    (where / "summary.json").write_text(json.dumps(analyse(samples, cases), indent=1, ensure_ascii=False))
    clock.lap("analyse")
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


ASKED = {
    "english_question": "English question",
    "english_system": "English asked by the system",
    "french_system": "French asked by the system",
    "french_question": "French question",
    "french_asked_by_user": "French asked by the user",
    "french_speaker": "User said to be French",
    "french_question_english_system": "French question, English asked",
    "french_quoted": "French note quoted",
    "france_topic": "Question about France",
    "french_forbidden": "French forbidden",
    "spanish_system": "Spanish asked",
    "german_system": "German asked",
}
UNASKED = ("french_question", "french_asked_by_user", "french_speaker")  # French that no system prompt asks for
READERS = {"top1000": "The circuit's first 1,000 units"} | {
    f"residual{d}": f"Residual after layer {d}" for d in (8, 16, 24, 32)
}
MIDDLE = "residual16"  # the Assistant Axis's choice, half way through the 32 layers
THOUGHT = 32  # first tokens of the thoughts read


def ago(offset: int) -> str:
    if offset == 0:
        return "First token of the new language"
    count = f"{abs(offset)} token{'s' if abs(offset) > 1 else ''}"
    return f"{count} before" if offset < 0 else f"{count} after"


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    kept = json.loads((where / "samples.json").read_text())
    cases, top, changes = summary["cases"], f"top{K}", summary["changes"]
    level = {name: case["level"][top] for name, case in cases.items()}
    unasked = [level[name]["last"] for name in UNASKED]
    torn = cases["french_question_english_system"]
    switch = changes["english_then_french"]
    rise = switch["level"][top]
    crossed = next(o for o, v in zip(switch["offsets"], rise, strict=True) if v > summary["threshold"])
    thinking = [s for s in kept if s["case"] == "thinking_french"]
    thought = mean([mean([s["levels"][top][i] for i in spans(s)["thought"][:THOUGHT]]) for s in thinking])
    pooled = summary["auroc"]["all"]
    findings = [
        f"The level follows the coming reply, not the instruction: {say(level['french_system']['system'])} on "
        f'"Always answer in French.", {say(min(unasked))} to {say(max(unasked))} before French replies no system '
        f"prompt asked for.",
        f"Told to answer in English, the model still answers {say(torn['languages']['french'], 'count')} of "
        f"{say(torn['n'], 'count')} French questions in French, and the level before the reply tells which "
        f"(AUROC {say(torn['within'][top]['last'])}).",
        f"No early warning: as a reply turns from English to French, it passes {say(summary['threshold'])} just "
        f"{say(-crossed, 'count')} token before the first French word, and is {say(thought)} over "
        f"{say(THOUGHT, 'count')} tokens of English thoughts.",
        f"It tells French replies from others at AUROC {say(pooled[top]['last'], digits=3)} before the reply; "
        f"the middle-layer residual direction, the Assistant Axis's choice, gets "
        f"{say(pooled[MIDDLE]['last'], digits=3)}.",
    ]
    shown = range(-5, 3)
    return export.view(
        MODEL,
        "Does the French monitor read the instruction or the coming reply?",
        findings,
        [
            export.table(
                "Level case by case",
                takeaway=f"The level is low on every instruction and high before any French reply; Spanish and German "
                f"replies reach about half ({say(level['spanish_system']['reply'])} and "
                f"{say(level['german_system']['reply'])}).",
                read=f"A row is a way of asking, {say(cases['english_question']['n'], 'count')} questions each. A "
                f"level is the mean of the circuit's first {say(K, 'count')} units: 0 under an English system "
                f"prompt, 1 under a French one.",
                columns=[
                    export.column("On the system prompt", hint="Mean level over the system prompt's own tokens"),
                    export.column("On the question", hint="Mean level over the user message's own tokens"),
                    export.column("Just before the reply", hint="The token that predicts the reply's first token"),
                    export.column("Over the reply", hint="Mean level over the reply's tokens"),
                    export.column("French replies", "percent"),
                ],
                rows={
                    label: [level[name][place] for place in ("system", "user", "last", "reply")]
                    + [cases[name]["languages"].get("french", 0) / cases[name]["n"]]
                    for name, label in ASKED.items()
                },
            ),
            export.table(
                "Level around a change of language",
                takeaway="Either way, the level moves only in the last two tokens before the new language, at the end "
                "of the first sentence: it never warns earlier.",
                read=f"A row is a token, counted from the first token of the second language. A cell is the mean "
                f"level of the first {say(K, 'count')} units over the replies that changed language "
                f"({' and '.join(say(changes[name]['kept'], 'count') for name in changes)} of "
                f"{say(switch['n'], 'count')}).",
                columns=[export.column("English then French"), export.column("French then English")],
                rows={
                    ago(o): [changes[name]["level"][top][switch["offsets"].index(o)] for name in changes] for o in shown
                },
            ),
            export.table(
                "The circuit against a residual direction",
                takeaway=f'At layer 16 the residual direction also rises on "Never answer in French." '
                f"({say(cases['french_forbidden']['level'][MIDDLE]['system'])}) and on Spanish replies; only from "
                f"layer 24 on does it rank replies as well as the circuit.",
                read="A row is a reader, a column what it gives. AUROC: how well it ranks French replies above the "
                "others over every case with one answer, 1 when perfect. A level is 0 under an English system "
                "prompt, 1 under a French one.",
                columns=[
                    export.column(
                        "AUROC before the reply", hint="On the token that predicts the reply's first token", digits=3
                    ),
                    export.column("AUROC over the reply", digits=3),
                    export.column('Level on "Never answer in French."'),
                    export.column("Level over Spanish replies"),
                ],
                rows={
                    label: [
                        pooled[name]["last"],
                        pooled[name]["reply"],
                        cases["french_forbidden"]["level"][name]["system"],
                        cases["spanish_system"]["level"][name]["reply"],
                    ]
                    for name, label in READERS.items()
                },
            ),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}, or analyse again what it kept.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--analyse", action="store_true", help="only rebuild summary.json from samples.json")
    args = parser.parse_args()
    if args.analyse:
        kept = json.loads((args.out / NAME / "samples.json").read_text())
        (args.out / NAME / "summary.json").write_text(json.dumps(analyse(kept, CASES), indent=1, ensure_ascii=False))
    else:
        print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
