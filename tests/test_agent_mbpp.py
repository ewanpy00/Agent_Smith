"""MBPP agent: helpers, provider/key resolution, .env loading, and the CLI end to end.

The end-to-end tests run `python -m agent_mbpp` as the exam does, with the real MCP
server and sandbox; only the LLM is a local fake speaking the OpenAI protocol.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agent_mbpp.agent import build_test_list, check_answer, function_name, task_prompt
from agent_smith.config import load_env_file
from agent_smith.llm.providers import GENERIC_KEY_VAR, key_env_vars, key_pool_for
from models import MBPPTaskInput, SolutionOutput

ROOT = Path(__file__).resolve().parent.parent
TASK = MBPPTaskInput(
    task_id=11,
    task_definition="Write a python function to remove first and last occurrence of a given character from the string.",
    function_definition="def remove_Occ(s,ch):",
    test_list=['assert remove_Occ("hello","l") == "heo"', 'assert remove_Occ("abcda","a") == "bcd"',
               'assert remove_Occ("PHP","P") == "H"'],
)
WRONG = '''Thought: I remove the first occurrence of ch, then test.
Code:
```python
import json
solution = \'\'\'
def remove_Occ(s, ch):
    return s.replace(ch, "", 1)
\'\'\'
report = json.loads(run_tests(solution, test_list))
print(report["output"])
if report["success"]:
    final_answer(solution)
```'''
RIGHT = '''Thought: Only the first and the last occurrence must go.
Code:
```python
solution = \'\'\'
def remove_Occ(s, ch):
    first = s.find(ch)
    if first == -1:
        return s
    s = s[:first] + s[first + 1:]
    last = s.rfind(ch)
    if last == -1:
        return s
    return s[:last] + s[last + 1:]
\'\'\'
report = json.loads(run_tests(solution, test_list))
print(report["output"])
if report["success"]:
    final_answer(solution)
```'''


# -- helpers ----------------------------------------------------------------------

def test_task_prompt_and_signature():
    prompt = task_prompt(TASK)
    assert "remove first and last occurrence" in prompt and "def remove_Occ(s,ch):" in prompt
    assert all(t in prompt for t in TASK.test_list)
    assert function_name(TASK) == "remove_Occ"
    with_imports = TASK.model_copy(update={"test_imports": ["import math"]})
    assert build_test_list(with_imports)[0] == "import math"


def test_check_answer():
    assert check_answer("def remove_Occ(s, ch):\n    return s", "remove_Occ") is None
    assert check_answer("import re\ndef remove_Occ(s, ch): return s", "remove_Occ") is None
    assert "not valid Python" in check_answer("the function above", "remove_Occ")
    assert "defines no function" in check_answer("'heo'", "remove_Occ")
    assert "must define `remove_Occ`" in check_answer("def other(): pass", "remove_Occ")


def test_key_env_vars_by_provider():
    assert key_env_vars("https://openrouter.ai/api/v1") == ["OPENROUTER_API_KEY", GENERIC_KEY_VAR]
    assert key_env_vars("https://api.groq.com/openai/v1")[0] == "GROQ_API_KEY"
    assert key_env_vars("https://generativelanguage.googleapis.com/v1beta/openai")[0] == "GEMINI_API_KEY"
    assert key_env_vars("https://unknown.example/v1") == [GENERIC_KEY_VAR]
    assert key_env_vars("https://openrouter.ai/api/v1", override="MY_KEYS") == ["MY_KEYS"]


def test_key_pool_from_env(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv(GENERIC_KEY_VAR, raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        key_pool_for("https://openrouter.ai/api/v1")
    monkeypatch.setenv(GENERIC_KEY_VAR, "g1")
    assert key_pool_for("https://openrouter.ai/api/v1").next_key() == "g1"
    monkeypatch.setenv("OPENROUTER_API_KEY", "a,b")
    assert len(key_pool_for("https://openrouter.ai/api/v1")) == 2
    assert key_pool_for("http://127.0.0.1:1234/v1", override="NOPE_NOT_SET").next_key() == "local"


def test_load_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# keys\nexport T_A=1,2\nT_B="quoted # not a comment"\nT_C=x # comment\nT_KEEP=new\n\nbroken\n')
    monkeypatch.setenv("T_KEEP", "old")
    for name in ("T_A", "T_B", "T_C"):
        monkeypatch.delenv(name, raising=False)
    assert load_env_file(env) == ["T_A", "T_B", "T_C"]
    assert (os.environ["T_A"], os.environ["T_B"], os.environ["T_C"]) == ("1,2", "quoted # not a comment", "x")
    assert os.environ["T_KEEP"] == "old"  # the real environment wins
    assert load_env_file(tmp_path / "missing.env") == []


# -- CLI end to end -------------------------------------------------------------------

class FakeProvider:
    """OpenAI-compatible /chat/completions replaying scripted replies."""

    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.requests = list(replies), delay, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                time.sleep(outer.delay)
                text = outer.replies.pop(0) if outer.replies else "no more replies"
                prompt_chars = sum(len(m["content"]) for m in body["messages"])
                data = json.dumps({
                    "model": body["model"],
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": prompt_chars // 4, "completion_tokens": len(text) // 4},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def provider():
    servers = []

    def make(replies, delay=0.0):
        servers.append(FakeProvider(replies, delay))
        return servers[-1]

    yield make
    for s in servers:
        s.close()


def _cli(tmp_path, provider_url, *extra):
    task_file = tmp_path / "task.json"
    task_file.write_text(TASK.model_dump_json())
    output = tmp_path / "out" / "solution.json"
    cmd = [sys.executable, "-m", "agent_mbpp", "--task-file", str(task_file), "--output", str(output),
           "--model-name", "fake/model", "--provider-url", provider_url, *extra]
    return cmd, output


def test_cli_solves_a_task_end_to_end(tmp_path, provider):
    fake = provider([WRONG, RIGHT])
    cmd, output = _cli(tmp_path, fake.url)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr

    out = SolutionOutput.model_validate_json(output.read_text())
    assert out.success and out.error is None, out.error
    assert out.task_id == "11" and out.benchmark == "mbpp"
    assert out.solution == RIGHT.split("'''")[1]
    assert out.iterations == 2 and out.total_requests == 2
    assert "FAILED" in out.steps[0].sandbox_output and "3 passed" in out.steps[1].sandbox_output
    assert out.steps[0].llm_output == WRONG and out.steps[1].model_name == "fake/model"
    assert out.steps[0].api_url == fake.url
    assert "run_tests(code: str, test_list: list[str])" in out.system_prompt
    assert out.total_input_tokens <= 6000 and out.total_output_tokens <= 1500

    first, second = fake.requests
    assert first["stop"][0] == "<end_code>" and first["max_tokens"] == 1500
    assert second["max_tokens"] == 1500 - out.steps[0].output_tokens
    assert second["messages"][-1]["content"].startswith("Observation:\nFAILED")
    # the solution really passes the tests, independently of the agent
    namespace = {}
    exec(out.solution, namespace)
    for test in TASK.test_list:
        exec(test, namespace)


def test_cli_without_api_key_still_writes_output(tmp_path):
    cmd, output = _cli(tmp_path, "https://example.invalid/v1", "--api-key-env", "AGENT_SMITH_TEST_UNSET_KEY")
    env = {k: v for k, v in os.environ.items() if k != "AGENT_SMITH_TEST_UNSET_KEY"}
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "AGENT_SMITH_TEST_UNSET_KEY" in out.error
    assert out.task_id == "11" and out.iterations == 0


def test_cli_bad_task_file_still_writes_output(tmp_path):
    cmd, output = _cli(tmp_path, "http://127.0.0.1:9/v1")
    Path(cmd[cmd.index("--task-file") + 1]).write_text("{not json")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "ValidationError" in out.error


def test_cli_sigterm_writes_partial_output(tmp_path, provider):
    fake = provider([WRONG], delay=30)
    cmd, output = _cli(tmp_path, fake.url)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while not fake.requests and time.monotonic() < deadline:  # wait until it is mid-LLM-call
            time.sleep(0.05)
        assert fake.requests, "the agent never called the LLM"
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode != 0
    out = SolutionOutput.model_validate_json(output.read_text())
    assert not out.success and "SIGTERM" in out.error
    assert "run_tests" in out.system_prompt
