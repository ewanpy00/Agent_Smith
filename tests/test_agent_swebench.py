"""SWE-bench agent: helpers, the system prompt, and the CLI end to end with a real container.

The end-to-end tests run `python -m agent_swebench` as the exam does, against a tiny
image built from tests/docker (Python, git and a buggy /testbed repo); only the LLM is
a local fake. They are skipped when Docker is not available. Every test also checks that
no container is left behind: cleanup is graded.
"""
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_smith.prompts.system import build_system_prompt
from agent_swebench.agent import check_patch, task_prompt
from agent_swebench.docker import container_name, image_platform
from models import SolutionOutput, SWEBenchTaskInput

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "agent-smith-test:latest"
EVAL_SCRIPT = """\
set -uxo pipefail
cd /testbed
: '>>>>> Start Test Output'
python -c "from calc import add; assert add(2, 3) == 5, add(2, 3)" && echo PASSED
: '>>>>> End Test Output'
"""
TASK = SWEBenchTaskInput(
    instance_id="demo__calc-1",
    problem_statement="add(2, 3) returns -1 instead of 5.",
    docker_image=IMAGE,
    eval_script=EVAL_SCRIPT,
    hints_text="Look at calc.py.",
    repo="demo/calc",
)
EXPLORE = '''Thought: I look at the function and run the tests.
Code:
```python
print(search_function_or_class_definition_in_code("add"))
print(read_file("calc.py"))
print(run_tests())
```'''
FIX = '''Thought: add subtracts. I fix it, check the tests and submit.
Code:
```python
print(edit_file("calc.py", "return a - b", "return a + b"))
out = run_tests()
print(out)
if "PASSED" in out:
    final_answer(get_patch())
```'''
EDIT_ONLY = '''Thought: I fix it.
Code:
```python
print(edit_file("calc.py", "return a - b", "return a + b"))
```'''


# -- helpers --------------------------------------------------------------------

def test_task_prompt():
    prompt = task_prompt(TASK)
    assert "demo/calc" in prompt and "/testbed" in prompt
    assert "returns -1" in prompt and "Look at calc.py." in prompt
    assert "Hints" not in task_prompt(TASK.model_copy(update={"hints_text": "  "}))
    long = task_prompt(TASK.model_copy(update={"problem_statement": "x" * 50_000}))
    assert "characters cut" in long and len(long) < 15_000


def test_check_patch():
    assert check_patch("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n") is None
    assert "empty" in check_patch("")
    assert "not a git diff" in check_patch("I fixed it")


def test_container_naming_and_platform():
    assert container_name("sympy__sympy-14711", "42") == "agent-smith-sympy__sympy-14711-42"
    assert container_name("a/b c", "1") == "agent-smith-a-b-c-1"
    assert image_platform("swebench/sweb.eval.x86_64.sympy_1776_sympy-14711:latest") == "linux/amd64"
    assert image_platform(IMAGE) is None


def test_swebench_system_prompt():
    prompt = build_system_prompt("swebench", "## Sandbox manual")
    assert "final_answer(get_patch())" in prompt and "/testbed" in prompt
    assert prompt.endswith("## Sandbox manual")


# -- CLI end to end (Docker) -------------------------------------------------------

def _docker_ok() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@pytest.fixture(scope="session")
def image():
    if not _docker_ok():
        pytest.skip("Docker is not available")
    built = subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(ROOT / "tests" / "docker")],
                           capture_output=True, text=True, timeout=600)
    if built.returncode != 0:
        pytest.skip(f"could not build the test image: {built.stderr.strip()[-300:]}")
    return IMAGE


def _containers(instance_id: str) -> list:
    out = subprocess.run(["docker", "ps", "-a", "--filter", f"name=agent-smith-{instance_id}",
                          "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    return out.split()


def _cli(tmp_path, provider_url, task=TASK, *extra):
    task_file = tmp_path / "task.json"
    task_file.write_text(task.model_dump_json())
    output = tmp_path / "out" / "solution.json"
    cmd = [sys.executable, "-m", "agent_swebench", "--task-file", str(task_file), "--output", str(output),
           "--model-name", "fake/model", "--provider-url", provider_url, *extra]
    return cmd, output


def test_cli_fixes_the_bug_in_a_container(tmp_path, provider, image):
    fake = provider([EXPLORE, FIX])
    cmd, output = _cli(tmp_path, fake.url)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr

    out = SolutionOutput.model_validate_json(output.read_text())
    assert out.success and out.error is None, out.error
    assert out.task_id == "demo__calc-1" and out.benchmark == "swebench"
    assert out.solution.startswith("diff --git a/calc.py b/calc.py") and out.solution.endswith("\n")
    assert "-    return a - b\n+    return a + b" in out.solution
    assert out.iterations == 2
    first, second = out.steps
    assert "/testbed/calc.py:1 def add(a, b):" in first.sandbox_output
    assert "AssertionError: -1" in first.sandbox_output and "setup" not in first.sandbox_output
    assert "PASSED" in second.sandbox_output
    assert "run_command(command: str, workdir: str = '.')" in out.system_prompt
    assert fake.requests[0]["max_tokens"] == 10_000
    assert _containers(TASK.instance_id) == []


def test_cli_keeps_unsubmitted_changes_at_the_limit(tmp_path, provider, image):
    fake = provider([EDIT_ONLY, EXPLORE])
    cmd, output = _cli(tmp_path, fake.url, TASK, "--max-iterations", "2")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "iteration limit (2)" in out.error
    assert "+    return a + b" in out.solution
    assert "budget is almost spent" in fake.requests[1]["messages"][-1]["content"]
    assert _containers(TASK.instance_id) == []


def test_cli_disable_tools_hides_them(tmp_path, provider, image):
    fake = provider(["Thought: probe.\nCode:\n```python\nprint(callable(read_file))\nprint(run_command)\n```"])
    cmd, output = _cli(tmp_path, fake.url, TASK, "--max-iterations", "1",
                       "--disable-tools", "find_references,run_command")
    subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    out = SolutionOutput.model_validate_json(output.read_text())
    assert "### find_references" not in out.system_prompt and "### run_command" not in out.system_prompt
    assert "### read_file" in out.system_prompt
    assert out.steps[0].sandbox_output.startswith("True\n")
    assert "NameError: name 'run_command' is not defined" in out.steps[0].sandbox_output
    assert _containers(TASK.instance_id) == []


def test_cli_missing_image_fails_cleanly(tmp_path, provider, image):
    task = TASK.model_copy(update={"docker_image": "agent-smith-test:does-not-exist", "instance_id": "demo__missing-1"})
    cmd, output = _cli(tmp_path, provider([]).url, task)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "docker pull" in out.error
    assert _containers("demo__missing-1") == []


def test_cli_sigterm_removes_the_container(tmp_path, provider, image):
    fake = provider([EXPLORE], delay=60)
    cmd, output = _cli(tmp_path, fake.url)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120
        while not fake.requests and time.monotonic() < deadline:  # wait until it is mid-LLM-call
            time.sleep(0.1)
        assert fake.requests, "the agent never called the LLM"
        assert len(_containers(TASK.instance_id)) == 1
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode != 0
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "SIGTERM" in out.error
    assert _containers(TASK.instance_id) == []
