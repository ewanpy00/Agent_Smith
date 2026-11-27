"""The agent loop: Thought -> Code -> Observation (own implementation, no agent frameworks)."""
from __future__ import annotations

from typing import Callable, Collection, Dict, List, Optional

from agent_smith.agent.limits import Limits
from agent_smith.agent.metrics import MetricsRecorder
from agent_smith.extraction.extractor import END_CODE, ExtractionResult, extract_code
from agent_smith.llm.base import LLMClient, LLMError, LLMResponse
from agent_smith.sandbox.executor import ExecutionResult, Sandbox
from models import SolutionOutput, StepMetrics

# <end_code> ends a python block; the others end the alternative formats right after
# the call, so the model cannot go on and invent the tool's output.
DEFAULT_STOP = [END_CODE, "\nObservation:", "</tool_call>", "</function_calls>"]

MIN_OUTPUT_TOKENS = 64        # below this a reply cannot hold a useful step
MIN_CALL_SECONDS = 3.0        # below this an LLM call is not worth starting
DEFAULT_CHARS_PER_TOKEN = 3.0  # conservative guess until the provider reports real usage
INPUT_ESTIMATE_MARGIN = 1.1   # the estimate of the next prompt is padded by 10 %
WRAP_UP_STEPS = 2             # wrap-up warning when this many steps are left ...
WRAP_UP_OUTPUT_TOKENS = 1_000  # ... or this few output tokens
WRAP_UP_PROMPTS = 3           # ... or input tokens for fewer prompts than this
WRAP_UP_TIME_SHARE = 0.15     # ... or less than this share of the time limit

Message = Dict[str, str]
AnswerCheck = Callable[[str], Optional[str]]


class AgentLoop:
    """Orchestrator.

    One iteration: call the LLM (with stop sequences) -> extract code -> run it in
    the sandbox -> feed the observation back. Stops on final_answer(), on
    max_iterations, or when a token limit would be exceeded.

    Every abnormal situation must produce explicit feedback to the LLM: no code
    block, malformed block interpreted anyway, timeout with partial output,
    truncated tool output, syntax/lint error after an edit.
    Errors must be handled gracefully: a crash during evaluation is a failure.

    Limits are enforced *before* they are hit, since exceeding one fails the task:
    - iterations: the loop runs at most `limits.max_iterations` times;
    - output tokens: each call gets `max_tokens` = what is left of the budget;
    - input tokens: the next prompt is estimated (calibrated on the provider's real
      counts) and the loop stops when it would not fit;
    - time: LLM calls and sandbox runs get the time that is left as their timeout,
      minus `safety_margin` seconds kept for writing the output.
    KeyboardInterrupt / SystemExit are never swallowed: the partial result is kept
    in `last_output` and the exception is re-raised for the caller to shut down.

    Long tasks (SWE-bench) re-send a growing history on every step, so input tokens
    grow quadratically. With `keep_full_observations=k` only the last k observations
    stay whole; older ones are cut to `old_observation_chars` (the model has already
    acted on them). With `wrap_up_hint` (e.g. "final_answer(get_patch())") the model
    is told to finish when a limit is close, instead of being cut off without an answer.
    """

    def __init__(
        self,
        llm: LLMClient,
        sandbox: Sandbox,
        system_prompt: str,
        limits: Limits,
        benchmark: str,
        task_id: str,
        *,
        known_tools: Optional[Collection[str]] = None,
        answer_check: Optional[AnswerCheck] = None,
        stop_sequences: Optional[List[str]] = None,
        max_observation_chars: int = 4_000,
        keep_full_observations: Optional[int] = None,
        old_observation_chars: int = 600,
        wrap_up_hint: Optional[str] = None,
        safety_margin: float = 5.0,
        started_at: Optional[float] = None,
    ) -> None:
        self.llm = llm
        self.sandbox = sandbox
        self.system_prompt = system_prompt
        self.limits = limits
        self.benchmark = benchmark
        self.task_id = task_id
        self.known_tools = set(known_tools) if known_tools is not None else None
        self.answer_check = answer_check
        self.stop_sequences = list(DEFAULT_STOP if stop_sequences is None else stop_sequences)
        self.max_observation_chars = max_observation_chars
        self.keep_full_observations = keep_full_observations
        self.old_observation_chars = old_observation_chars
        self.wrap_up_hint = wrap_up_hint
        self.safety_margin = safety_margin
        self.started_at = started_at
        self.recorder = MetricsRecorder(task_id, benchmark, system_prompt, started_at=started_at)
        self.last_output: Optional[SolutionOutput] = None
        self._chars_per_token = DEFAULT_CHARS_PER_TOKEN

    # -- public ------------------------------------------------------------

    def run(self, task_prompt: str) -> SolutionOutput:
        self.recorder = MetricsRecorder(self.task_id, self.benchmark, self.system_prompt,
                                        started_at=self.started_at)
        try:
            self.last_output = self._run(task_prompt)
        except (KeyboardInterrupt, SystemExit) as exc:
            self.last_output = self.recorder.build(False, "", f"Agent interrupted ({type(exc).__name__})")
            raise
        except Exception as exc:  # a bug or an unexpected sandbox failure must not crash the CLI
            self.last_output = self.recorder.build(False, "", f"Agent error: {type(exc).__name__}: {exc}")
        return self.last_output

    # -- the loop ----------------------------------------------------------

    def _run(self, task_prompt: str) -> SolutionOutput:
        messages: List[Message] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        observations: List[int] = []  # indexes of the observation messages
        for step in range(1, self.limits.max_iterations + 1):
            problem = self._budget_problem(messages)
            if problem:
                return self.recorder.build(False, "", f"Stopped before step {step}: {problem}")

            try:
                reply = self.llm.complete(
                    messages,
                    stop=self.stop_sequences or None,
                    max_tokens=self.limits.max_output_tokens - self.recorder.output_tokens,
                    timeout=self._time_left(),
                )
            except LLMError as exc:
                self.recorder.add_failed_requests(exc.attempts)
                return self.recorder.build(False, "", f"LLM call failed at step {step}: {exc}")
            self._calibrate(messages, reply)

            extraction = extract_code(reply.text, self.known_tools)
            result = None
            if extraction.code:
                result = self.sandbox.execute(extraction.code, timeout=max(self._time_left(), 0.0))
            observation = self._observation(extraction, result)
            self.recorder.add_step(self._step_metrics(step, reply, extraction, result))

            if result is not None and result.final_answer is not None:
                rejection = self.answer_check(result.final_answer) if self.answer_check else None
                if rejection is None:
                    return self.recorder.build(True, result.final_answer)
                observation += f"\n[note] final_answer() was rejected and the run continues: {rejection}"

            messages.append({"role": "assistant", "content": self._history_text(reply.text)})
            messages.append({"role": "user", "content": f"Observation:\n{observation}"})
            observations.append(len(messages) - 1)
            self._compact(messages, observations)
            wrap_up = self._wrap_up_note(step, messages)
            if wrap_up:
                messages[-1]["content"] += f"\n{wrap_up}"

        return self.recorder.build(
            False, "", f"Reached the iteration limit ({self.limits.max_iterations}) without final_answer()"
        )

    # -- limits ------------------------------------------------------------

    def _time_left(self) -> float:
        """Seconds left for work, the safety margin already taken off."""
        return self.limits.timeout_seconds - self.recorder.elapsed - self.safety_margin

    def _estimate_tokens(self, messages: List[Message]) -> int:
        chars = sum(len(m["content"]) for m in messages)
        return int(chars / self._chars_per_token * INPUT_ESTIMATE_MARGIN) + 1

    def _calibrate(self, messages: List[Message], reply: LLMResponse) -> None:
        """Learn this model's chars-per-token ratio from the usage the provider reported."""
        if reply.input_tokens > 0:
            chars = sum(len(m["content"]) for m in messages)
            self._chars_per_token = max(chars / reply.input_tokens, 1.0)

    def _budget_problem(self, messages: List[Message]) -> Optional[str]:
        """Why the next LLM call must not be made, or None if it fits every limit."""
        if self._time_left() < MIN_CALL_SECONDS:
            return f"the {self.limits.timeout_seconds}s time limit is about to be reached"
        output_left = self.limits.max_output_tokens - self.recorder.output_tokens
        if output_left < MIN_OUTPUT_TOKENS:
            return (f"only {output_left} of {self.limits.max_output_tokens} output tokens are left")
        needed = self._estimate_tokens(messages)
        input_left = self.limits.max_input_tokens - self.recorder.input_tokens
        if needed > input_left:
            return (f"the next prompt (~{needed} tokens) does not fit in the {input_left} input tokens "
                    f"left of {self.limits.max_input_tokens}")
        return None

    def _wrap_up_note(self, step: int, messages: List[Message]) -> Optional[str]:
        """Tell the model to finish now if the next step may well be its last one."""
        steps_left = self.limits.max_iterations - step
        if self.wrap_up_hint is None or steps_left <= 0:
            return None
        output_left = self.limits.max_output_tokens - self.recorder.output_tokens
        input_left = self.limits.max_input_tokens - self.recorder.input_tokens
        if steps_left <= WRAP_UP_STEPS:
            reason = f"{steps_left} step(s) left"
        elif output_left < WRAP_UP_OUTPUT_TOKENS:
            reason = f"{output_left} output tokens left"
        elif input_left < WRAP_UP_PROMPTS * self._estimate_tokens(messages):
            reason = f"{input_left} input tokens left"
        elif self._time_left() < WRAP_UP_TIME_SHARE * self.limits.timeout_seconds:
            reason = f"{int(self._time_left())}s left"
        else:
            return None
        return (f"[note] The budget is almost spent ({reason}). Finish now: make the last "
                f"necessary change and call {self.wrap_up_hint}.")

    # -- history -----------------------------------------------------------

    def _compact(self, messages: List[Message], observations: List[int]) -> None:
        """Shorten the observation that just left the window of the last k kept whole."""
        k = self.keep_full_observations
        if k is None or len(observations) <= k:
            return
        message = messages[observations[-k - 1]]
        body = message["content"][len("Observation:\n"):]
        limit = self.old_observation_chars
        if len(body) <= limit:
            return
        head = limit * 2 // 3
        tail = limit - head
        message["content"] = (f"Observation:\n{body[:head]}\n[... older output shortened, "
                              f"{len(body) - limit} characters omitted ...]\n{body[-tail:]}")

    # -- feedback ----------------------------------------------------------

    @staticmethod
    def _sandbox_text(result: ExecutionResult) -> str:
        """What the sandbox returned, verbatim (goes to StepMetrics.sandbox_output)."""
        parts = [result.output.rstrip("\n")] if result.output else []
        if result.error:
            parts.append(result.error)
        return "\n".join(parts)

    def _observation(self, extraction: ExtractionResult, result: Optional[ExecutionResult]) -> str:
        """The text the LLM sees: notes about how its reply was handled, then the sandbox output."""
        notes = [f"[note] {w}" for w in extraction.warnings]
        if result is None:
            return "\n".join(notes)

        text = self._sandbox_text(result)
        if result.error and result.error.rstrip().splitlines()[-1].startswith(("SyntaxError", "IndentationError")):
            notes.append("[note] Nothing was executed: the code does not parse. Fix the syntax error.")
        if result.timed_out:
            notes.append("[note] The step hit the sandbox time limit; the output is partial. "
                         "Do less work per step or make the code faster.")
        if result.truncated:
            notes.append("[note] The output was too large and was truncated. Print less "
                         "(slices, counts, summaries).")
        if len(text) > self.max_observation_chars:
            keep = self.max_observation_chars // 2
            omitted = len(text) - 2 * keep
            text = f"{text[:keep]}\n[... {omitted} characters omitted ...]\n{text[-keep:]}"
            notes.append(f"[note] The output had more than {self.max_observation_chars} characters; "
                         f"the middle part was cut. Print less.")
        if not text and result.final_answer is None:
            text = "(the code ran without errors and printed nothing; use print() to see values)"
        return "\n".join(notes + ([text] if text else []))

    @staticmethod
    def _history_text(reply_text: str) -> str:
        """The assistant turn as kept in the conversation.

        The stop sequence itself is not returned by the API; adding it back keeps the
        history in the format the model is asked to produce.
        """
        text = reply_text.rstrip()
        if not text:
            return "(empty reply)"
        if text.endswith("```"):
            text += END_CODE
        return text

    def _step_metrics(self, step: int, reply: LLMResponse, extraction: ExtractionResult,
                      result: Optional[ExecutionResult]) -> StepMetrics:
        return StepMetrics(
            step=step,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            request_time_ms=round(reply.latency_ms, 1),
            api_url=reply.api_url,
            model_name=reply.model_name,
            llm_output=reply.text,
            sandbox_input=extraction.code,
            sandbox_output=self._sandbox_text(result) if result is not None else "",
            retries=reply.retries,
        )
