"""CLI: uv run python -m agent_swebench --task-file T --output O --model-name M --provider-url U

Always writes a valid SolutionOutput to --output (see agent_smith.runner) and always
removes the task's Docker container, also when the exam's timeout sends SIGTERM.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from agent_smith.agent.limits import SWEBENCH_LIMITS
from agent_smith.runner import run_agent_cli
from agent_swebench.agent import BENCHMARK, SWEBenchAgent
from models import SWEBenchTaskInput


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--disable-tools", default="",
                        help="comma-separated MCP tools to hide from the agent (ablation runs)")


def _make_agent(task, llm, config, limits, started, args) -> SWEBenchAgent:
    disabled = {name.strip() for name in args.disable_tools.split(",") if name.strip()}
    return SWEBenchAgent(task, llm, config, limits=limits, started_at=started, disabled_tools=disabled)


def main(argv: Optional[List[str]] = None) -> int:
    return run_agent_cli(
        prog="agent_swebench",
        description="Solve one SWE-bench task",
        benchmark=BENCHMARK,
        task_model=SWEBenchTaskInput,
        task_id_of=lambda task: task.instance_id,
        limits=SWEBENCH_LIMITS,
        make_agent=_make_agent,
        argv=argv,
        add_arguments=_add_arguments,
    )


if __name__ == "__main__":
    sys.exit(main())
