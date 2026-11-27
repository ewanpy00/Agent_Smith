"""AgentLoop with a scripted LLM and the real sandbox: flow, feedback, limits, metrics."""
import json

import pytest

from agent_smith.agent.limits import Limits
from agent_smith.agent.loop import AgentLoop
from agent_smith.agent.metrics import MetricsRecorder
from agent_smith.llm.base import LLMClient, LLMError, LLMResponse
from agent_smith.sandbox.executor import Sandbox
from models import SandboxConfig, StepMetrics

ROOMY = Limits(max_iterations=5, max_input_tokens=100_000, max_output_tokens=10_000, timeout_seconds=120)


class ScriptedLLM(LLMClient):
    """Replays replies; a reply is a text, or an exception instance to raise."""

    def __init__(self, replies, input_tokens=100, output_tokens=20, retries=0):
        self.replies = list(replies)
        self.calls = []
        self.input_tokens, self.output_tokens, self.retries = input_tokens, output_tokens, retries

    def complete(self, messages, stop=None, max_tokens=None, timeout=None):
        self.calls.append({"messages": [dict(m) for m in messages], "stop": stop,
                           "max_tokens": max_tokens, "timeout": timeout})
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        produced = self.output_tokens if max_tokens is None else min(self.output_tokens, max_tokens)
        return LLMResponse(text=reply, input_tokens=self.input_tokens, output_tokens=produced,
                           latency_ms=12.5, retries=self.retries, model_name="fake/model",
                           api_url="http://fake/v1")


def code(body: str) -> str:
    return f"Thought: step\nCode:\n```python\n{body}\n```"


@pytest.fixture
def sandbox(tmp_path):
    def add(a, b):
        return a + b

    sb = Sandbox(SandboxConfig(allowed_directories=[str(tmp_path)], max_execution_time_seconds=5),
                 tools={"add": add})
    yield sb
    sb.close()


def make_loop(llm, sandbox, limits=ROOMY, **kwargs):
    return AgentLoop(llm, sandbox, "SYSTEM", limits, "mbpp", "7", known_tools={"add", "final_answer"}, **kwargs)


def test_solves_in_one_step_and_records_real_metrics(sandbox):
    llm = ScriptedLLM([code("print(add(2, 3))\nfinal_answer('def f(): return 5')")], retries=2)
    out = make_loop(llm, sandbox).run("task")
    assert out.success and out.error is None
    assert out.solution == "def f(): return 5"
    assert (out.iterations, out.total_requests) == (1, 3)  # 1 request + 2 retries
    assert (out.total_input_tokens, out.total_output_tokens) == (100, 20)
    assert out.system_prompt == "SYSTEM" and out.benchmark == "mbpp" and out.task_id == "7"
    step = out.steps[0]
    assert step.llm_output.startswith("Thought: step")
    assert step.sandbox_input == "print(add(2, 3))\nfinal_answer('def f(): return 5')"
    assert step.sandbox_output == "5"
    assert (step.api_url, step.model_name, step.retries, step.request_time_ms) == ("http://fake/v1", "fake/model", 2, 12.5)
    call = llm.calls[0]
    assert call["stop"][0] == "<end_code>"
    assert call["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert call["messages"][1] == {"role": "user", "content": "task"}


def test_observation_is_fed_back_and_state_persists(sandbox):
    llm = ScriptedLLM([code("x = add(1, 1)\nprint('x is', x)"), code("final_answer(str(x * 10))")])
    out = make_loop(llm, sandbox).run("task")
    assert out.success and out.solution == "20" and out.iterations == 2
    history = llm.calls[1]["messages"]
    assert history[2]["role"] == "assistant" and history[2]["content"].endswith("```<end_code>")
    assert history[3] == {"role": "user", "content": "Observation:\nx is 2"}


def test_no_code_gets_explicit_feedback(sandbox):
    llm = ScriptedLLM(["I would just return 42.", code("final_answer('42')")])
    out = make_loop(llm, sandbox).run("task")
    assert out.success
    assert out.steps[0].sandbox_input == "" and out.steps[0].sandbox_output == ""
    assert "No valid code block" in llm.calls[1]["messages"][-1]["content"]


def test_silent_code_and_errors_are_explained(sandbox):
    llm = ScriptedLLM([code("y = 1"), code("print(undefined_name)"), code("def broken(:"), code("final_answer('ok')")])
    make_loop(llm, sandbox).run("task")
    observations = [c["messages"][-1]["content"] for c in llm.calls[1:]]
    assert "printed nothing" in observations[0]
    assert "NameError" in observations[1]
    assert "does not parse" in observations[2]


def test_converted_tool_call_runs_and_is_reported(sandbox):
    llm = ScriptedLLM(['<tool_call>{"name": "add", "arguments": {"a": 4, "b": 5}}</tool_call>',
                       code("final_answer('done')")])
    out = make_loop(llm, sandbox).run("task")
    assert out.steps[0].sandbox_input == "result = add(a=4, b=5)\nprint(result)"
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "converted to Python" in feedback and feedback.endswith("9")


def test_long_output_is_cut_with_a_note(sandbox):
    llm = ScriptedLLM([code("print('a' * 5000)"), code("final_answer('x')")])
    make_loop(llm, sandbox, max_observation_chars=1000).run("task")
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "characters omitted" in feedback and "Print less" in feedback
    assert len(feedback) < 1400


def test_iteration_limit(sandbox):
    limits = ROOMY.model_copy(update={"max_iterations": 3})
    llm = ScriptedLLM([code("print(1)")] * 3)
    out = make_loop(llm, sandbox, limits).run("task")
    assert not out.success and out.iterations == 3
    assert "iteration limit (3)" in out.error


def test_output_budget_is_passed_and_enforced(sandbox):
    limits = ROOMY.model_copy(update={"max_output_tokens": 500})
    llm = ScriptedLLM([code("print(1)")] * 5, output_tokens=200)
    out = make_loop(llm, sandbox, limits).run("task")
    assert [c["max_tokens"] for c in llm.calls] == [500, 300, 100]
    assert out.total_output_tokens == 500  # never above the limit
    assert not out.success and "output tokens" in out.error


def test_input_budget_stops_before_calling(sandbox):
    limits = ROOMY.model_copy(update={"max_input_tokens": 50})
    llm = ScriptedLLM([code("print(1)")])
    out = make_loop(llm, sandbox, limits).run("x" * 1000)
    assert llm.calls == [] and out.iterations == 0
    assert "does not fit" in out.error


def test_time_limit_stops_the_loop(sandbox):
    limits = ROOMY.model_copy(update={"timeout_seconds": 4})
    out = make_loop(ScriptedLLM([]), sandbox, limits, safety_margin=2.0).run("task")
    assert not out.success and "time limit" in out.error


def test_llm_failure_is_recorded_not_raised(sandbox):
    llm = ScriptedLLM([code("print(1)"), LLMError("all keys exhausted", attempts=4)])
    out = make_loop(llm, sandbox).run("task")
    assert not out.success and "LLM call failed at step 2" in out.error
    assert out.iterations == 1 and out.total_requests == 1 + 4


def test_rejected_final_answer_continues(sandbox):
    llm = ScriptedLLM([code("final_answer('42')"), code("final_answer('def f(): pass')")])
    check = lambda answer: None if answer.startswith("def") else "not a function"
    out = make_loop(llm, sandbox, answer_check=check).run("task")
    assert out.success and out.solution == "def f(): pass" and out.iterations == 2
    assert "rejected" in llm.calls[1]["messages"][-1]["content"]


def test_keyboard_interrupt_propagates_with_partial_output(sandbox):
    llm = ScriptedLLM([code("print(1)"), KeyboardInterrupt()])
    loop = make_loop(llm, sandbox)
    with pytest.raises(KeyboardInterrupt):
        loop.run("task")
    assert loop.last_output is not None and loop.last_output.iterations == 1
    assert "interrupted" in loop.last_output.error


def test_unexpected_error_becomes_failed_output(sandbox):
    llm = ScriptedLLM([RuntimeError("boom")])
    out = make_loop(llm, sandbox).run("task")
    assert not out.success and "RuntimeError: boom" in out.error


def test_metrics_recorder_totals():
    now = [100.0]
    rec = MetricsRecorder("t", "mbpp", "S", started_at=90.0, clock=lambda: now[0])
    rec.add_step(StepMetrics(step=1, input_tokens=10, output_tokens=3, request_time_ms=1, retries=1))
    rec.add_step(StepMetrics(step=2, input_tokens=20, output_tokens=4, request_time_ms=1))
    rec.add_failed_requests(2)
    out = rec.build(False, "", "err")
    assert (out.iterations, out.total_requests, out.total_input_tokens, out.total_output_tokens) == (2, 5, 30, 7)
    assert out.total_time_seconds == 10.0
    assert json.loads(out.model_dump_json())["error"] == "err"


def test_old_observations_are_shortened(sandbox):
    llm = ScriptedLLM([code("print('a' * 900)"), code("print('b' * 900)"), code("print('c' * 900)"),
                       code("final_answer('x')")])
    make_loop(llm, sandbox, keep_full_observations=2, old_observation_chars=300).run("task")
    last = llm.calls[-1]["messages"]
    observations = [m["content"] for m in last if m["content"].startswith("Observation:")]
    assert "older output shortened" in observations[0] and len(observations[0]) < 400
    assert observations[1].endswith("b" * 900) and observations[2].endswith("c" * 900)
    assert llm.calls[1]["messages"][3]["content"].endswith("a" * 900)  # shortened only later


def test_wrap_up_note_when_steps_run_out(sandbox):
    limits = ROOMY.model_copy(update={"max_iterations": 4})
    llm = ScriptedLLM([code("print(1)")] * 4)
    make_loop(llm, sandbox, limits, wrap_up_hint="final_answer(get_patch())").run("task")
    notes = ["budget is almost spent" in c["messages"][-1]["content"] for c in llm.calls[1:]]
    assert notes == [False, True, True]
    assert "final_answer(get_patch())" in llm.calls[-1]["messages"][-1]["content"]


def test_no_wrap_up_note_by_default(sandbox):
    limits = ROOMY.model_copy(update={"max_iterations": 3})
    llm = ScriptedLLM([code("print(1)")] * 3)
    make_loop(llm, sandbox, limits).run("task")
    assert not any("budget" in c["messages"][-1]["content"] for c in llm.calls)
