"""CLI: uv run python -m agent_mbpp --task-file T --output O --model-name M --provider-url U

Always writes a valid SolutionOutput to --output, whatever happens: a bad task file,
a missing API key, an LLM outage or a SIGTERM from the exam's timeout all end up as
`success: false` with the reason in `error`. A crash would fail the task anyway, and
this way the reason is on record.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from agent_mbpp.agent import BENCHMARK, MBPPAgent
from agent_smith.agent.limits import MBPP_LIMITS
from agent_smith.agent.metrics import MetricsRecorder
from agent_smith.config import load_env_file, load_sandbox_config
from agent_smith.llm.providers import build_llm_client
from models import MBPPTaskInput, SolutionOutput

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agent_mbpp", description="Solve one MBPP task")
    parser.add_argument("--task-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--provider-url", required=True)
    parser.add_argument("--sandbox-config", type=Path, default=REPO_ROOT / "sandbox_template.json")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="extra .env to load (./.env and the repo's .env are always tried)")
    parser.add_argument("--api-key-env", default=None,
                        help="variable holding the keys (default: chosen from --provider-url)")
    parser.add_argument("--max-iterations", type=int, default=MBPP_LIMITS.max_iterations,
                        help=f"at most {MBPP_LIMITS.max_iterations} (subject limit)")
    return parser.parse_args(argv)


class OutputWriter:
    """Writes solution.json atomically, so a kill mid-write never leaves half a file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.done = False

    def write(self, output: SolutionOutput) -> None:
        self.done = True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(output.model_dump_json(indent=2))
        os.replace(tmp, self.path)


def main(argv: Optional[List[str]] = None) -> int:
    started = time.monotonic()
    args = parse_args(argv)
    writer = OutputWriter(args.output)
    agent: Optional[MBPPAgent] = None
    task_id = args.task_file.stem

    def failure(error: str) -> SolutionOutput:
        if agent is not None:
            return agent.partial_output(error)
        return MetricsRecorder(task_id, BENCHMARK, "", started_at=started).build(False, "", error)

    def on_sigterm(signum: int, _frame: object) -> None:
        # The exam kills the agent with SIGTERM at the time limit: record what was done,
        # then unwind (closing the sandbox and the MCP server) via SystemExit.
        if not writer.done:
            writer.write(failure("Terminated by SIGTERM (time limit)"))
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_sigterm)

    try:
        for env_file in (args.env_file, Path.cwd() / ".env", REPO_ROOT / ".env"):
            if env_file is not None:
                load_env_file(env_file)
        task = MBPPTaskInput.model_validate_json(args.task_file.read_text(encoding="utf-8"))
        task_id = str(task.task_id)
        if not 1 <= args.max_iterations <= MBPP_LIMITS.max_iterations:
            raise ValueError(f"--max-iterations must be between 1 and {MBPP_LIMITS.max_iterations}")
        limits = MBPP_LIMITS.model_copy(update={"max_iterations": args.max_iterations})
        llm = build_llm_client(args.model_name, args.provider_url, api_key_env=args.api_key_env)
        agent = MBPPAgent(task, llm, load_sandbox_config(args.sandbox_config),
                          limits=limits, started_at=started)
        output = agent.solve()
    except KeyboardInterrupt:
        writer.write(failure("Interrupted (KeyboardInterrupt)"))
        return 130
    except Exception as exc:
        output = failure(f"{type(exc).__name__}: {exc}")

    writer.write(output)
    status = "solved" if output.success else f"not solved: {output.error}"
    print(f"[agent_mbpp] task {output.task_id} {status} "
          f"({output.iterations} steps, {output.total_input_tokens} in / {output.total_output_tokens} out "
          f"tokens, {output.total_time_seconds:.1f}s) -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
