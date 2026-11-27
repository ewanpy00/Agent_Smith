"""Everything SWE-bench-specific around the generic AgentLoop.

Architecture (subject V.4, option b): the sandbox runs on the host and the MCP tools
bridge into Docker. Pipeline: pull the task image -> start a container -> start
mcp_tools_swebench.py on the host in Docker mode (every tool call is a `docker exec`
into the container, where the repository is /testbed) -> generate the sandbox manual
from its tool schemas -> run the loop -> SolutionOutput (benchmark="swebench",
solution = the git patch) -> remove the container, whatever happened.
"""
from __future__ import annotations

import os
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Collection, Dict, Optional

from agent_smith.agent.limits import SWEBENCH_LIMITS, Limits
from agent_smith.agent.loop import AgentLoop
from agent_smith.agent.metrics import MetricsRecorder
from agent_smith.llm.base import LLMClient
from agent_smith.mcp_client.client import MCPClient
from agent_smith.mcp_client.manual import build_sandbox_manual
from agent_smith.prompts.system import build_system_prompt
from agent_smith.sandbox.executor import Sandbox
from agent_swebench.docker import Container, container_name
from models import SandboxConfig, SolutionOutput, SWEBenchTaskInput

BENCHMARK = "swebench"
MCP_SERVER = Path(__file__).resolve().parent.parent / "mcp_tools_swebench.py"
TESTBED = "/testbed"
SAFETY_MARGIN = 30.0            # seconds kept for removing the container and writing the output
CONTAINER_GRACE = 120           # the container destroys itself this long after the time limit
MAX_OBSERVATION_CHARS = 6_000   # the latest observations, shown whole up to this size
KEEP_FULL_OBSERVATIONS = 2      # older observations are shortened ...
OLD_OBSERVATION_CHARS = 500     # ... to this many characters
WRAP_UP_HINT = "final_answer(get_patch())"
MAX_ISSUE_CHARS = 12_000
MAX_HINTS_CHARS = 3_000
SALVAGE_TIMEOUT = 20.0          # seconds to fetch the patch of a run that did not finish
DOCKER_ENV = ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")


def _cut(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else f"{text[:limit]}\n[... {len(text) - limit} characters cut ...]"


def task_prompt(task: SWEBenchTaskInput) -> str:
    """The first user message: the repository, the issue and the optional hints."""
    parts = [f"Repository: {task.repo or 'unknown'} (checked out at {TESTBED})",
             f"Issue:\n{_cut(task.problem_statement, MAX_ISSUE_CHARS)}"]
    if task.hints_text.strip():
        parts.append(f"Hints from the issue discussion:\n{_cut(task.hints_text, MAX_HINTS_CHARS)}")
    parts.append("Fix the issue in the repository's source code, then submit with final_answer(get_patch()).")
    return "\n\n".join(parts)


def check_patch(answer: str) -> Optional[str]:
    """Why `answer` cannot be the SWE-bench solution, or None if it looks like a patch."""
    if not answer.strip():
        return ("the patch is empty: nothing in the repository was changed. Fix the code with "
                "edit_file, then call final_answer(get_patch()).")
    if "diff --git" not in answer:
        return (f"it is not a git diff (it starts with {answer.strip()[:60]!r}). "
                "Call final_answer(get_patch()).")
    return None


def _as_patch(text: str) -> str:
    """git apply needs the final newline, which a tool round-trip may have dropped."""
    return text if not text or text.endswith("\n") else text + "\n"


class SWEBenchAgent:
    """Solves one SWE-bench task. `partial_output()` gives a valid result at any moment."""

    def __init__(
        self,
        task: SWEBenchTaskInput,
        llm: LLMClient,
        sandbox_config: SandboxConfig,
        *,
        limits: Limits = SWEBENCH_LIMITS,
        started_at: Optional[float] = None,
        disabled_tools: Collection[str] = (),
        server_command: Optional[str] = None,
    ) -> None:
        self.task = task
        self.llm = llm
        self.sandbox_config = sandbox_config
        self.limits = limits
        self.started_at = time.monotonic() if started_at is None else started_at
        self.disabled_tools = set(disabled_tools)
        self.server_command = server_command or shlex.join([sys.executable, str(MCP_SERVER)])
        self.container = Container(
            task.docker_image, container_name(task.instance_id, str(os.getpid())),
            lifetime=limits.timeout_seconds + CONTAINER_GRACE, workdir=TESTBED,
        )
        self.loop: Optional[AgentLoop] = None

    # -- time --------------------------------------------------------------

    @property
    def deadline(self) -> float:
        return self.started_at + self.limits.timeout_seconds - SAFETY_MARGIN

    def _time_left(self) -> float:
        return self.deadline - time.monotonic()

    # -- run ---------------------------------------------------------------

    def solve(self) -> SolutionOutput:
        with self.container:  # removed on every way out, SIGTERM included
            self.container.ensure_image(timeout=self._time_left())
            self.container.start()
            with tempfile.TemporaryDirectory(prefix="agent-smith-") as tmp:
                eval_script = Path(tmp) / "eval.sh"
                eval_script.write_text(self.task.eval_script, encoding="utf-8")
                with MCPClient(stdio_command=self.server_command, env=self._server_env(eval_script)) as mcp:
                    return self._solve_with(mcp)

    def _server_env(self, eval_script: Path) -> Dict[str, str]:
        env = {"SWEBENCH_CONTAINER": self.container.name, "SWEBENCH_TESTBED": TESTBED,
               "EVAL_SCRIPT_PATH": str(eval_script)}
        env.update({k: os.environ[k] for k in DOCKER_ENV if k in os.environ})
        return env

    def _solve_with(self, mcp: MCPClient) -> SolutionOutput:
        schemas = [t for t in mcp.list_tools() if t["name"] not in self.disabled_tools]
        tools = {name: fn for name, fn in mcp.as_python_functions(timeout=lambda: max(self._time_left(), 1.0)).items()
                 if name not in self.disabled_tools}
        # The first call copies the tools into the container: fail early and clearly if it cannot.
        check = mcp.call_tool("get_patch", {}, timeout=max(min(self._time_left(), 120.0), 1.0))
        if check.startswith("Error:"):
            raise RuntimeError(f"The tools do not work in the container: {check}")

        system_prompt = build_system_prompt(BENCHMARK, build_sandbox_manual(schemas))
        with Sandbox(self.sandbox_config, tools=tools) as sandbox:
            self.loop = AgentLoop(
                self.llm, sandbox, system_prompt, self.limits, BENCHMARK, self.task.instance_id,
                known_tools=[*tools, "final_answer"],
                answer_check=check_patch,
                max_observation_chars=MAX_OBSERVATION_CHARS,
                keep_full_observations=KEEP_FULL_OBSERVATIONS,
                old_observation_chars=OLD_OBSERVATION_CHARS,
                wrap_up_hint=WRAP_UP_HINT,
                safety_margin=SAFETY_MARGIN,
                started_at=self.started_at,
            )
            output = self.loop.run(task_prompt(self.task))
        if output.success:
            return output.model_copy(update={"solution": _as_patch(output.solution)})
        return self._salvage(mcp, output)

    def _salvage(self, mcp: MCPClient, output: SolutionOutput) -> SolutionOutput:
        """A run stopped by a limit keeps what it changed: the patch goes into `solution`
        (`success` stays false: the agent did not submit it)."""
        timeout = min(SALVAGE_TIMEOUT, self._time_left() + SAFETY_MARGIN / 2)
        if timeout < 2:
            return output
        try:
            patch = mcp.call_tool("get_patch", {}, timeout=timeout)
        except Exception:
            return output
        if check_patch(patch) is not None:
            return output
        return output.model_copy(update={
            "solution": _as_patch(patch),
            "error": f"{output.error} (the unsubmitted changes are kept in `solution`)",
        })

    def partial_output(self, error: str) -> SolutionOutput:
        """Failed SolutionOutput holding every step recorded so far (real data only)."""
        if self.loop is not None:
            return self.loop.recorder.build(False, "", error)
        return MetricsRecorder(self.task.instance_id, BENCHMARK, "", started_at=self.started_at) \
            .build(False, "", error)
