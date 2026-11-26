"""Collects per-step data and builds the SolutionOutput written to solution.json."""
from __future__ import annotations

import time
from typing import Callable, List, Optional

from models import SolutionOutput, StepMetrics


class MetricsRecorder:
    """Records every step (LLM output, sandbox input/output, tokens, retries).

    solution.json is inspected to verify the data comes from real execution,
    so nothing here may be fabricated: every number is either reported by the
    provider (tokens), measured (time) or counted (requests, steps).
    """

    def __init__(self, task_id: str, benchmark: str, system_prompt: str,
                 started_at: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """`started_at` (a `clock()` reading) lets the CLI count its own setup time too."""
        self.task_id = task_id
        self.benchmark = benchmark
        self.system_prompt = system_prompt
        self._clock = clock
        self._started = clock() if started_at is None else started_at
        self._steps: List[StepMetrics] = []
        self._failed_requests = 0  # requests of LLM calls that never produced a step

    # -- recording ---------------------------------------------------------

    def add_step(self, step: StepMetrics) -> None:
        self._steps.append(step)

    def add_failed_requests(self, count: int) -> None:
        """Count HTTP requests of an LLM call that failed for good (they cost quota too)."""
        self._failed_requests += max(count, 0)

    # -- running totals (the loop checks its limits against these) ------------

    @property
    def steps(self) -> List[StepMetrics]:
        return list(self._steps)

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self._steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self._steps)

    @property
    def requests(self) -> int:
        """Every request sent: one per step plus its retries, plus failed calls."""
        return sum(1 + s.retries for s in self._steps) + self._failed_requests

    @property
    def elapsed(self) -> float:
        return self._clock() - self._started

    # -- output --------------------------------------------------------------

    def build(self, success: bool, solution: str, error: Optional[str] = None) -> SolutionOutput:
        """Compute totals (iterations, requests, tokens, wall-clock time) and build the output."""
        return SolutionOutput(
            task_id=self.task_id,
            benchmark=self.benchmark,
            success=success,
            solution=solution,
            iterations=len(self._steps),
            total_requests=self.requests,
            total_input_tokens=self.input_tokens,
            total_output_tokens=self.output_tokens,
            total_time_seconds=round(self.elapsed, 3),
            steps=self.steps,
            system_prompt=self.system_prompt,
            error=error,
        )
