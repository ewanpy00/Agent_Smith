"""Fixtures shared by the agent CLI tests: a fake OpenAI-compatible provider."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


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
