"""Everything MBPP-specific around the generic AgentLoop.

Pipeline: start the MBPP MCP server (stdio subprocess) -> generate the sandbox manual
from its tool schemas -> start the sandbox with the tools injected and `test_list`
predefined -> run the loop -> SolutionOutput (benchmark="mbpp", solution = the code).
"""
from __future__ import annotations

import ast
import re
import shlex
import sys
from pathlib import Path
from typing import List, Optional

from agent_smith.agent.limits import MBPP_LIMITS, Limits
from agent_smith.agent.loop import AgentLoop
from agent_smith.agent.metrics import MetricsRecorder
from agent_smith.llm.base import LLMClient
from agent_smith.mcp_client.client import MCPClient
from agent_smith.mcp_client.manual import build_sandbox_manual
from agent_smith.prompts.system import build_system_prompt
from agent_smith.sandbox.executor import Sandbox
from models import MBPPTaskInput, SandboxConfig, SolutionOutput

BENCHMARK = "mbpp"
MCP_SERVER = Path(__file__).resolve().parent.parent / "mcp_tools_mbpp.py"
SAFETY_MARGIN = 10.0            # seconds kept for `uv run` start-up, teardown and writing the output
MAX_OBSERVATION_CHARS = 2_000   # observations are re-sent every step: keep them small


def build_test_list(task: MBPPTaskInput) -> List[str]:
    """The checks run_tests gets: the task's imports first, then its assertions."""
    return [*task.test_imports, *task.test_list]


def function_name(task: MBPPTaskInput) -> Optional[str]:
    """Name of the function the task asks for, read from its signature."""
    match = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", task.function_definition)
    return match.group(1) if match else None


def task_prompt(task: MBPPTaskInput) -> str:
    """The first user message: the task, the required function and its tests."""
    tests = "\n".join(build_test_list(task)) or "(no tests given)"
    return (
        f"Task: {task.task_definition.strip()}\n"
        f"Function: {task.function_definition.strip()}\n\n"
        f"`test_list` (already defined in the sandbox):\n{tests}"
    )


def check_answer(answer: str, expected: Optional[str]) -> Optional[str]:
    """Why `answer` cannot be the MBPP solution, or None if it is acceptable.

    Catches the classic slips before they cost the task: submitting a value or a
    description instead of the source code, or code without the required function.
    """
    try:
        tree = ast.parse(answer)
    except SyntaxError as exc:
        return (f"it is not valid Python ({exc.msg}, line {exc.lineno}). "
                "Pass the full source code of the function as a string.")
    defined = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
    if not defined:
        return "it defines no function. Pass the source code of the function, not its result."
    if expected and expected not in defined:
        return f"it must define `{expected}`, but it defines: {', '.join(sorted(defined))}."
    return None


class MBPPAgent:
    """Solves one MBPP task. `partial_output()` gives a valid result at any moment."""

    def __init__(
        self,
        task: MBPPTaskInput,
        llm: LLMClient,
        sandbox_config: SandboxConfig,
        *,
        limits: Limits = MBPP_LIMITS,
        started_at: Optional[float] = None,
        mcp_command: Optional[str] = None,
    ) -> None:
        self.task = task
        self.llm = llm
        self.sandbox_config = sandbox_config
        self.limits = limits
        self.started_at = started_at
        self.mcp_command = mcp_command or shlex.join([sys.executable, str(MCP_SERVER)])
        self.loop: Optional[AgentLoop] = None

    def solve(self) -> SolutionOutput:
        with MCPClient(stdio_command=self.mcp_command) as mcp:
            tools = mcp.as_python_functions()
            system_prompt = build_system_prompt(BENCHMARK, build_sandbox_manual(mcp.list_tools()))
            with Sandbox(self.sandbox_config, tools=tools) as sandbox:
                setup = sandbox.execute(f"test_list = {build_test_list(self.task)!r}")
                if setup.error:
                    raise RuntimeError(f"Could not define test_list in the sandbox: {setup.error}")
                expected = function_name(self.task)
                self.loop = AgentLoop(
                    self.llm, sandbox, system_prompt, self.limits, BENCHMARK, str(self.task.task_id),
                    known_tools=[*tools, "final_answer"],
                    answer_check=lambda answer: check_answer(answer, expected),
                    max_observation_chars=MAX_OBSERVATION_CHARS,
                    safety_margin=SAFETY_MARGIN,
                    started_at=self.started_at,
                )
                return self.loop.run(task_prompt(self.task))

    def partial_output(self, error: str) -> SolutionOutput:
        """Failed SolutionOutput holding every step recorded so far (real data only)."""
        if self.loop is not None:
            return self.loop.recorder.build(False, "", error)
        return MetricsRecorder(str(self.task.task_id), BENCHMARK, "", started_at=self.started_at) \
            .build(False, "", error)
