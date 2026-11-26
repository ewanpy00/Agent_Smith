"""Provider-agnostic LLM interface (subject IV.2, V.6: switch providers without refactoring)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional


class LLMError(Exception):
    """Raised when the LLM call fails for good (all retries and keys exhausted).

    `attempts` is how many HTTP requests were sent before giving up, so the agent
    can still count them in SolutionOutput.total_requests.
    """

    def __init__(self, message: str, attempts: int = 0) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass
class LLMResponse:
    """One completed LLM call; the fields feed StepMetrics."""
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    retries: int
    model_name: str
    api_url: str


class LLMClient(ABC):
    """What the agent loop needs from any provider."""

    @abstractmethod
    def complete(
        self,
        messages: List[Dict[str, str]],
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """Send chat messages and return the response.

        `stop` carries sequences such as "<end_code>" so the model does not
        hallucinate tool output after a code block (subject V.6).
        `max_tokens` caps this one generation (the agent passes what is left of
        its cumulative output budget). `timeout` caps the whole call in seconds,
        retries and back-off sleeps included, so the agent never overruns its
        wall-clock limit inside the client.
        Must retry on rate limits/timeouts and rotate keys; the number of
        retries goes into LLMResponse.retries.
        """
