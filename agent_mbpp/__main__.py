"""CLI: uv run python -m agent_mbpp --task-file T --output O --model-name M --provider-url U

Always writes a valid SolutionOutput to --output (see agent_smith.runner).
"""
from __future__ import annotations

import sys
from typing import List, Optional

from agent_mbpp.agent import BENCHMARK, MBPPAgent
from agent_smith.agent.limits import MBPP_LIMITS
from agent_smith.runner import run_agent_cli
from models import MBPPTaskInput


def main(argv: Optional[List[str]] = None) -> int:
    return run_agent_cli(
        prog="agent_mbpp",
        description="Solve one MBPP task",
        benchmark=BENCHMARK,
        task_model=MBPPTaskInput,
        task_id_of=lambda task: str(task.task_id),
        limits=MBPP_LIMITS,
        make_agent=lambda task, llm, config, limits, started, _args: MBPPAgent(
            task, llm, config, limits=limits, started_at=started),
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
