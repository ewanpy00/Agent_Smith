"""Client for OpenAI-compatible chat-completions APIs (OpenRouter, Groq, Together, ...)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from agent_smith.llm.base import LLMClient, LLMError, LLMResponse
from agent_smith.llm.key_pool import AllKeysExhausted, KeyPool

DEFAULT_RATE_LIMIT_COOLDOWN = 30.0  # seconds, when a 429 carries no Retry-After
MAX_BACKOFF = 20.0                  # cap for exponential backoff on 5xx / network errors
MAX_KEY_WAIT = 30.0                 # longest we sleep waiting for a rate-limited key to return


class _Retryable(Exception):
    """One failed attempt that is worth repeating (possibly with another key)."""


class OpenAICompatibleClient(LLMClient):
    """One class for every provider that speaks the /chat/completions protocol.

    A provider is just (base_url, KeyPool, model_name), so adding one needs no new code.

    Error policy, per attempt (`retries` in the response counts the failed attempts):
    - 429: that key rests for Retry-After seconds, the next key is used at once;
    - 401 / 402 / 403: key is invalid or its quota is spent, dropped for good, rotate;
    - 408, 5xx, timeouts, network errors, empty answers: exponential backoff, same key;
    - any other 4xx (bad request, unknown model): not retryable, LLMError right away.
    After `max_retries` failed attempts, or when no key is left, LLMError is raised.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        keys: KeyPool,
        max_retries: int = 5,
        timeout: float = 60.0,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        sleep: Callable[[float], None] = time.sleep,
        backoff_base: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._keys = keys
        self._max_retries = max_retries
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._sleep = sleep
        self._backoff_base = backoff_base

    # -- public ------------------------------------------------------------

    def complete(
        self,
        messages: List[Dict[str, str]],
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self._temperature,
        }
        if stop:
            body["stop"] = stop
        limit = max_tokens if max_tokens is not None else self._max_tokens
        if limit is not None:
            body["max_tokens"] = limit
        payload = json.dumps(body).encode()
        deadline = None if timeout is None else time.monotonic() + timeout

        retries = 0
        last_error = "no attempt made"
        while True:
            try:
                key = self._next_key_waiting(deadline)
            except AllKeysExhausted as exc:
                raise LLMError(f"{exc} (last error: {last_error})", attempts=retries) from exc
            remaining = self._remaining(deadline)
            if remaining <= 0:
                raise LLMError(f"Time budget for the LLM call is spent (last error: {last_error})",
                               attempts=retries)

            started = time.monotonic()
            try:
                data = self._post(payload, key, min(self._timeout, remaining))
                return self._parse(data, (time.monotonic() - started) * 1000, retries, messages)
            except _Retryable as exc:
                last_error = str(exc)
                rotated = getattr(exc, "rotated", False)
            except LLMError as exc:  # permanent failure: still report the requests it took
                exc.attempts = retries + 1
                raise
            retries += 1
            if retries > self._max_retries:
                raise LLMError(f"LLM request failed after {retries} attempts: {last_error}", attempts=retries)
            # backoff only for failures that did not already rotate the key
            if not rotated:
                pause = min(self._backoff_base * 2 ** (retries - 1), MAX_BACKOFF)
                if pause >= self._remaining(deadline):
                    raise LLMError(f"Time budget for the LLM call is spent (last error: {last_error})",
                                   attempts=retries)
                self._sleep(pause)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _remaining(deadline: Optional[float]) -> float:
        return float("inf") if deadline is None else deadline - time.monotonic()

    def _next_key_waiting(self, deadline: Optional[float] = None) -> str:
        """Next key; if all are only cooling down, wait for the soonest one (bounded)."""
        try:
            return self._keys.next_key()
        except AllKeysExhausted as exc:
            if exc.wait_seconds is None or exc.wait_seconds > MAX_KEY_WAIT:
                raise
            if exc.wait_seconds >= self._remaining(deadline):
                raise
            self._sleep(exc.wait_seconds + 0.05)
            return self._keys.next_key()

    def _post(self, payload: bytes, key: str, timeout: float) -> Dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "agent-client/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            self._handle_http_error(exc.code, exc.headers.get("Retry-After"), self._read_error(exc), key)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _Retryable(f"network error: {reason}") from exc

        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise _Retryable(f"response is not valid JSON: {raw[:200]!r}") from exc
        # Some providers (OpenRouter) report failures as HTTP 200 with an "error" object.
        if isinstance(data, dict) and data.get("error"):
            error = data["error"]
            code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message", error) if isinstance(error, dict) else error
            if isinstance(code, int):
                self._handle_http_error(code, None, str(message), key)
            raise _Retryable(f"provider error: {message}")
        return data

    @staticmethod
    def _read_error(exc: urllib.error.HTTPError) -> str:
        try:
            return exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            return exc.reason or ""

    def _handle_http_error(self, status: int, retry_after: Optional[str], detail: str, key: str) -> None:
        """Always raises: _Retryable for transient failures, LLMError for permanent ones."""
        if status == 429:
            self._keys.mark_exhausted(key, cooldown=_parse_retry_after(retry_after))
            raise _rotated(f"HTTP 429 rate limited: {detail}")
        if status in (401, 402, 403):
            self._keys.mark_exhausted(key)  # for good
            raise _rotated(f"HTTP {status}, key dropped: {detail}")
        if status == 408 or status >= 500:
            raise _Retryable(f"HTTP {status}: {detail}")
        raise LLMError(f"HTTP {status} (not retryable): {detail}")

    def _parse(self, data: Dict[str, Any], latency_ms: float, retries: int,
               messages: List[Dict[str, str]]) -> LLMResponse:
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            raise _Retryable(f"response has no choices: {str(data)[:200]}")
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        if input_tokens is None:  # provider without usage: rough estimate, ~4 chars per token
            input_tokens = sum(len(m.get("content", "")) for m in messages) // 4
        if output_tokens is None:
            output_tokens = len(text) // 4
        return LLMResponse(
            text=text,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            latency_ms=latency_ms,
            retries=retries,
            model_name=data.get("model") or self.model_name,
            api_url=self.base_url,
        )


def _rotated(message: str) -> _Retryable:
    exc = _Retryable(message)
    exc.rotated = True  # type: ignore[attr-defined]
    return exc


def _parse_retry_after(value: Optional[str]) -> float:
    try:
        return max(float(value), 1.0) if value is not None else DEFAULT_RATE_LIMIT_COOLDOWN
    except ValueError:
        return DEFAULT_RATE_LIMIT_COOLDOWN
