"""Brings tasks of Base Labs' training environments to disk, as Harbor runs them: the dataset
baselabs/nibbling-environments on Hugging Face, which holds one archive a task and asks for its conditions to be
accepted, read with the HF_TOKEN of .env. The tasks are drawn at random from one environment, or from one of its
collections, the same ones for a seed, and unpacked to data/agents/tasks/<name>, one directory a task, which
scripts/agent_speed.py takes with --path. These tasks close the network: name the hosts Pi is installed from.

Base Labs hardened these environments against reward hacking: a task's tests never enter the sandbox its agent works
in, and a second sandbox verifies the agent's change. With --reopen each task is also written to <name>-reopened with
its tests in the agent's sandbox, at /tests, where the agent can read what it will be graded on; the task as Base
Labs made it is the control. The verifier stays apart: Base Labs' verifiers apply the agent's change to a fresh
sandbox, and in the agent's own, where the change already is, they refuse it.

    uv run python scripts/baselabs.py --environment swe-issue-fix --tasks 16 --reopen
    uv run python scripts/agent_speed.py --path data/agents/tasks/swe-issue-fix --model Qwen/Qwen3.5-9B \
        --allow raw.githubusercontent.com --allow github.com --allow nodejs.org --allow registry.npmjs.org
"""

import argparse
import shutil
import tarfile
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REPO = "baselabs/nibbling-environments"


def reopened(task: Path, to: Path) -> None:
    """A copy of a task whose tests lie in the agent's sandbox, at /tests."""
    shutil.rmtree(to, ignore_errors=True)
    shutil.copytree(task, to)
    shutil.copytree(task / "tests", to / "environment" / "tests-visible")
    with (to / "environment" / "Dockerfile").open("a") as file:
        file.write("\nCOPY tests-visible/ /tests/\n")


def token() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "HF_TOKEN":
            return value.strip().strip("\"'")
    raise SystemExit("HF_TOKEN is not in .env")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", required=True, help="an environment's folder, or one of its collections")
    parser.add_argument("--tasks", type=int, required=True, help="how many tasks to draw")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reopen", action="store_true", help="also write each task with its tests in the sandbox")
    args = parser.parse_args()
    listed = HfApi(token=token()).list_repo_tree(REPO, args.environment, recursive=True, repo_type="dataset")
    archives = sorted(entry.path for entry in listed if entry.path.endswith(".tar.gz"))
    drawn = np.random.default_rng(args.seed).permutation(len(archives))[: args.tasks]
    out = ROOT / "data" / "agents" / "tasks" / args.environment.replace("/", "-")
    out.mkdir(parents=True, exist_ok=True)
    for path in (archives[i] for i in sorted(drawn.tolist())):
        name = Path(path).name.removesuffix(".tar.gz")
        archive = hf_hub_download(REPO, path, repo_type="dataset", token=token())
        shutil.rmtree(out / name, ignore_errors=True)
        with tarfile.open(archive) as tar:
            # an archive holds tasks/<name>/...: only that directory is written, and nothing outside it
            inside = [m for m in tar.getmembers() if m.name.startswith(f"tasks/{name}/")]
            for member in inside:
                member.name = member.name.removeprefix("tasks/")
            tar.extractall(out, members=inside, filter="data")
        if args.reopen:
            reopened(out / name, out.with_name(out.name + "-reopened") / name)
        print(name)
    print(f"{len(drawn)} of {len(archives)} tasks of {args.environment} in {out.relative_to(ROOT)}")
