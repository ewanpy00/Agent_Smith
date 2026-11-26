"""LLM layer tests: KeyPool logic and the client against a real local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent_smith.llm.base import LLMError
from agent_smith.llm.key_pool import AllKeysExhausted, KeyPool
from agent_smith.llm.openai_compatible import OpenAICompatibleClient


# -- KeyPool -------------------------------------------------------------------

def test_round_robin_and_dedup():
    pool = KeyPool(["a", "b", " a ", ""])
    assert [pool.next_key() for _ in range(4)] == ["a", "b", "a", "b"]


def test_from_env(monkeypatch):
    monkeypatch.setenv("TEST_KEYS", "k1, k2 ,")
    assert len(KeyPool.from_env("TEST_KEYS")) == 2
    monkeypatch.delenv("TEST_KEYS")
    with pytest.raises(ValueError):
        KeyPool.from_env("TEST_KEYS")


def test_permanent_and_temporary_exhaustion():
    now = [0.0]
    pool = KeyPool(["a", "b"], clock=lambda: now[0])
    pool.mark_exhausted("a")                 # for good
    pool.mark_exhausted("b", cooldown=10)    # for 10 s
    with pytest.raises(AllKeysExhausted) as info:
        pool.next_key()
    assert info.value.wait_seconds == 10
    now[0] = 11
    assert pool.next_key() == "b"
    pool.mark_exhausted("b")
    with pytest.raises(AllKeysExhausted) as info:
        pool.next_key()
    assert info.value.wait_seconds is None


# -- client against a local server --------------------------------------------

class _Server:
    """Replays scripted (status, body, headers) replies and records every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                outer.requests.append({
                    "path": self.path,
                    "auth": self.headers["Authorization"],
                    "body": json.loads(self.rfile.read(length)),
                })
                status, body, headers = outer.script.pop(0)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _ok(text="hello", prompt=11, completion=3):
    return (200, {"model": "m", "choices": [{"message": {"content": text}}],
                  "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}, {})


@pytest.fixture
def serve():
    servers = []

    def make(script):
        server = _Server(script)
        servers.append(server)
        return server

    yield make
    for s in servers:
        s.close()


def _client(server, keys=("k1", "k2"), **kwargs):
    sleeps = []
    client = OpenAICompatibleClient(server.url, "m", KeyPool(list(keys)), sleep=sleeps.append, **kwargs)
    return client, sleeps


def test_success_sends_stop_and_reports_usage(serve):
    server = serve([_ok("Thought\n```python\nx=1\n```")])
    client, _ = _client(server)
    reply = client.complete([{"role": "user", "content": "hi"}], stop=["<end_code>"])
    assert reply.text.startswith("Thought")
    assert (reply.input_tokens, reply.output_tokens, reply.retries) == (11, 3, 0)
    assert reply.api_url == server.url
    req = server.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer k1"
    assert req["body"]["stop"] == ["<end_code>"]


def test_429_rotates_to_next_key(serve):
    server = serve([(429, {"error": "slow down"}, {"Retry-After": "5"}), _ok()])
    client, sleeps = _client(server)
    reply = client.complete([{"role": "user", "content": "hi"}])
    assert reply.retries == 1
    assert [r["auth"] for r in server.requests] == ["Bearer k1", "Bearer k2"]
    assert sleeps == []  # rotation is immediate, no backoff


def test_invalid_key_is_dropped_for_good(serve):
    server = serve([(401, {"error": "bad key"}, {}), _ok(), _ok()])
    client, _ = _client(server)
    client.complete([{"role": "user", "content": "x"}])
    client.complete([{"role": "user", "content": "x"}])
    assert [r["auth"] for r in server.requests] == ["Bearer k1", "Bearer k2", "Bearer k2"]


def test_single_key_waits_out_rate_limit(serve):
    server = serve([(429, {}, {"Retry-After": "2"}), _ok()])
    client, sleeps = _client(server, keys=("only",))
    # a fake clock would be needed to really elapse the cooldown; here the pool reports
    # the wait, the client sleeps (fake sleep) and the key is then still cooling down
    with pytest.raises(LLMError):
        client.complete([{"role": "user", "content": "x"}])
    assert sleeps and sleeps[0] >= 2


def test_server_error_backs_off_then_succeeds(serve):
    server = serve([(500, {"error": "boom"}, {}), (503, {}, {}), _ok()])
    client, sleeps = _client(server)
    reply = client.complete([{"role": "user", "content": "x"}])
    assert reply.retries == 2
    assert sleeps == [1.0, 2.0]


def test_error_object_inside_http_200(serve):
    server = serve([(200, {"error": {"code": 429, "message": "limit"}}, {}), _ok()])
    client, _ = _client(server)
    assert client.complete([{"role": "user", "content": "x"}]).retries == 1


def test_bad_request_is_not_retried(serve):
    server = serve([(400, {"error": "unknown model"}, {})])
    client, _ = _client(server)
    with pytest.raises(LLMError, match="400"):
        client.complete([{"role": "user", "content": "x"}])
    assert len(server.requests) == 1


def test_gives_up_after_max_retries(serve):
    server = serve([(500, {}, {})] * 3)
    client, _ = _client(server, max_retries=2)
    with pytest.raises(LLMError, match="3 attempts"):
        client.complete([{"role": "user", "content": "x"}])
    assert len(server.requests) == 3


def test_missing_usage_is_estimated(serve):
    server = serve([(200, {"choices": [{"message": {"content": "abcdefgh"}}]}, {})])
    client, _ = _client(server)
    reply = client.complete([{"role": "user", "content": "a" * 40}])
    assert (reply.input_tokens, reply.output_tokens) == (10, 2)


def test_all_keys_dead_raises_llm_error(serve):
    server = serve([(401, {}, {}), (401, {}, {})])
    client, _ = _client(server)
    with pytest.raises(LLMError, match="exhausted"):
        client.complete([{"role": "user", "content": "x"}])


def test_per_call_max_tokens_overrides_default(serve):
    server = serve([_ok(), _ok()])
    client, _ = _client(server, max_tokens=100)
    client.complete([{"role": "user", "content": "x"}])
    client.complete([{"role": "user", "content": "x"}], max_tokens=7)
    assert [r["body"]["max_tokens"] for r in server.requests] == [100, 7]


def test_time_budget_stops_retries(serve):
    server = serve([(500, {}, {})] * 3)
    client, sleeps = _client(server, backoff_base=5.0)
    with pytest.raises(LLMError, match="Time budget") as info:
        client.complete([{"role": "user", "content": "x"}], timeout=1.0)
    assert len(server.requests) == 1 and sleeps == []  # a 5 s back-off would overrun 1 s
    assert info.value.attempts == 1


def test_llm_error_counts_attempts(serve):
    server = serve([(400, {"error": "bad"}, {}), (500, {}, {}), (500, {}, {})])
    client, _ = _client(server, max_retries=1)
    with pytest.raises(LLMError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.attempts == 1
    with pytest.raises(LLMError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.attempts == 2
