"""Multiple API keys per provider with rotation (mandatory, subject V.6.1)."""
from __future__ import annotations

import os
import threading
import time
from typing import Callable, Dict, List, Optional

from agent_smith.llm.base import LLMError


class AllKeysExhausted(LLMError):
    """Every key is out of rotation (permanently, or for `wait_seconds` more)."""

    def __init__(self, message: str, wait_seconds: Optional[float] = None) -> None:
        super().__init__(message)
        self.wait_seconds = wait_seconds  # None: nothing will recover on its own


class KeyPool:
    """Round-robin pool of API keys that skips keys hitting rate limits/quotas.

    Two kinds of "exhausted":
    - temporary (`cooldown` seconds): per-minute rate limit, the key comes back by itself;
    - permanent (`cooldown=None`): invalid key or spent daily quota.
    Thread-safe. The clock is injectable for tests.
    """

    def __init__(self, keys: List[str], clock: Callable[[], float] = time.monotonic) -> None:
        cleaned = [k.strip() for k in keys if k and k.strip()]
        if not cleaned:
            raise ValueError("KeyPool needs at least one API key")
        self._keys = list(dict.fromkeys(cleaned))  # drop duplicates, keep order
        self._clock = clock
        self._lock = threading.Lock()
        self._cursor = 0
        self._blocked_until: Dict[str, float] = {}  # key -> clock time; inf = permanent

    @classmethod
    def from_env(cls, env_var: str) -> "KeyPool":
        """Read comma-separated keys from an environment variable (never hardcode keys)."""
        raw = os.environ.get(env_var, "")
        keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not keys:
            raise ValueError(f"Environment variable {env_var} is empty or not set "
                             "(expected comma-separated API keys)")
        return cls(keys)

    def __len__(self) -> int:
        return len(self._keys)

    def next_key(self) -> str:
        """Return the next usable key; raise AllKeysExhausted when there is none right now."""
        with self._lock:
            now = self._clock()
            for offset in range(len(self._keys)):
                index = (self._cursor + offset) % len(self._keys)
                key = self._keys[index]
                if self._blocked_until.get(key, 0.0) <= now:
                    self._blocked_until.pop(key, None)
                    self._cursor = (index + 1) % len(self._keys)
                    return key
            waits = [t - now for t in self._blocked_until.values() if t != float("inf")]
            if waits:
                wait = max(min(waits), 0.0)
                raise AllKeysExhausted(f"All API keys are rate limited, next one frees up in {wait:.0f}s", wait)
            raise AllKeysExhausted("All API keys are exhausted or invalid")

    def mark_exhausted(self, key: str, cooldown: Optional[float] = None) -> None:
        """Take a key out of rotation (quota exhausted or rate limited).

        `cooldown` in seconds makes it temporary; without it the key is dropped for good.
        """
        with self._lock:
            if key not in self._keys:
                return
            until = float("inf") if cooldown is None else self._clock() + max(cooldown, 0.0)
            # never shorten an existing block (a permanent one stays permanent)
            self._blocked_until[key] = max(self._blocked_until.get(key, 0.0), until)
