"""Whether a model studied can drive a real coding harness, and what a trial holds: Pi (github.com/earendil-works/pi)
run by Harbor (github.com/harbor-framework/harbor) on a dataset's tasks or on tasks on disk, each in its own sandbox
on Modal, the model answering through an OpenAI-compatible endpoint, Tinker's unless another is named. It prints,
for each trial, its reward, how long it took, and the tokens the model read and wrote over its turns. Harbor runs
from a tool environment of its own, at the version pinned here, so that the project does not depend on it; it writes
its jobs to data/agents. What this prints goes to gpu.toml by hand.

    uv run python scripts/agent_speed.py --dataset hello-world@1.0 --model Qwen/Qwen3.5-9B --tasks 1
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARBOR = "harbor[modal]==0.30.0"
TINKER = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


def launch(args: argparse.Namespace, where: Path) -> None:
    """One Harbor job: every task's trials, Pi installed in each sandbox and pointed at the endpoint. The oracle
    takes no model."""
    command = [
        "uvx", "--python", "3.12", "--from", HARBOR, "harbor", "run",
        *(["--path", args.path] if args.path else ["--dataset", args.dataset, "--n-tasks", str(args.tasks)]),
        "--n-samples", str(args.samples), "--n-concurrent", str(args.concurrent), "--env", "modal",
        "--agent", args.agent, "--env-file", str(ROOT / ".env"), "--jobs-dir", str(where.parent),
        "--job-name", where.name, "--yes", "--quiet",
    ]  # fmt: skip
    if args.agent == "pi":
        command += [
            "--model", args.model, "--skip-model-parsing-and-provider-mapping", "--base-url", args.base_url,
            "--api-key-name", args.key_name, "--api-format", "openai_chat_completions",
            "--agent-kwarg", f"max_turns={args.turns}", "--agent-kwarg", f"max_output_tokens={args.reply_tokens}",
            "--agent-kwarg", f"context_window={args.context}",
        ]  # fmt: skip
    for name in args.task or []:
        command += ["--include-task-name", name]
    for host in args.allow or []:
        command += ["--allow-environment-host", host]
    subprocess.run(command, cwd=ROOT, check=True)


def told(where: Path) -> list[dict]:
    """What each trial of a job wrote of itself, read from its result.json."""
    out = []
    for path in sorted(where.glob("*/result.json")):
        result = json.loads(path.read_text())
        agent, verifier = result.get("agent_result") or {}, result.get("verifier_result") or {}
        spent = [datetime.fromisoformat(result[key]).timestamp() for key in ("started_at", "finished_at")
                 if result.get(key)]  # fmt: skip
        steps = []
        if (path.parent / "agent" / "trajectory.json").exists():
            steps = json.loads((path.parent / "agent" / "trajectory.json").read_text()).get("steps", [])
        prompts = [s["metrics"]["prompt_tokens"] for s in steps if (s.get("metrics") or {}).get("prompt_tokens")]
        out.append({
            "trial": path.parent.name, "reward": verifier.get("rewards"),
            "seconds": round(spent[1] - spent[0]) if len(spent) == 2 else None,
            "model_turns": len(prompts), "longest_prompt_tokens": max(prompts, default=None),
            "tokens_read": agent.get("n_input_tokens"), "tokens_written": agent.get("n_output_tokens"),
            "error": (result.get("exception_info") or {}).get("exception_type"),
        })  # fmt: skip
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="a Harbor dataset, as name@version")
    source.add_argument("--path", help="a task's directory on disk, or a directory of tasks, run whole")
    parser.add_argument("--model", help="the model studied, as the endpoint names it; Pi needs one")
    parser.add_argument("--agent", default="pi", help="oracle applies a task's own solution, to check its verifier")
    parser.add_argument("--tasks", type=int, default=1, help="how many of the dataset's tasks to run")
    parser.add_argument("--task", action="append", help="a task's name, to run it alone; repeatable")
    parser.add_argument("--allow", action="append",
                        help="a host Pi is installed from, for a task that closes the network; repeatable")  # fmt: skip
    parser.add_argument("--samples", type=int, default=1, help="trials a task")
    parser.add_argument("--concurrent", type=int, default=4, help="sandboxes at once")
    parser.add_argument("--turns", type=int, default=30, help="the most model turns a trial may take")
    parser.add_argument("--reply-tokens", type=int, default=2048, help="the most tokens the model writes a turn")
    parser.add_argument("--context", type=int, default=32768, help="the tokens Pi lets a prompt grow to")
    parser.add_argument("--base-url", default=TINKER)
    parser.add_argument("--key-name", default="TINKER_API_KEY", help="the variable of .env holding the endpoint's key")
    args = parser.parse_args()
    if args.agent == "pi" and not args.model:
        parser.error("Pi needs --model")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    who = args.model.split("/")[-1] if args.agent == "pi" else args.agent
    named = Path(args.path).name if args.path else args.dataset.split("@")[0].replace("/", "-")
    job = ROOT / "data" / "agents" / f"{named}.{who}.{stamp}"
    job.parent.mkdir(parents=True, exist_ok=True)
    launch(args, job)
    for trial in told(job):
        print(json.dumps(trial))
