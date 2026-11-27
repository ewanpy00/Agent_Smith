# PROGRESS — Agent Smith

Stage tracker for the project. Legend: ✅ done · 🟡 partial · ⬜ not started

Current state: sandbox, MCP (client + both servers), LLM layer, the MBPP agent and the
SWE-bench agent are implemented and covered by tests (104 passing). Both pipelines run end
to end against a local fake provider; the SWE-bench one with a real container (a tiny test
image), and the tools were checked by hand in the real `sympy__sympy-14711` image. Runs
with a real model and the moulinette are still to do (no API keys / moulinette locally).

---

## Overall stage

**Stages 1–2 of 5 done, stages 3–4 code-complete.** Next up: validate both agents with a
real model (`moulinette_eval validate mbpp`, target 4/5; `validate swebench`, target 2/3),
then the benchmark and the write-ups.

| # | Stage | Status |
|---|-------|--------|
| 1 | Skeleton: models, config, limits, package layout | ✅ |
| 2 | Sandbox + MCP + CLI (`uv run sandbox`) | ✅ |
| 3 | MBPP agent end-to-end (passes the moulinette) | 🟡 code + tests done, real-model/moulinette run pending |
| 4 | SWE-bench agent end-to-end (Docker + tools) | 🟡 code + tests done, real-model/moulinette run pending |
| 5 | Model benchmark, README, final polish | ⬜ |

---

## Modules

### Foundation

| Module | What it does | Status |
|--------|--------------|--------|
| `models.py` | `MBPPTaskInput`, `SWEBenchTaskInput`, `StepMetrics`, `SolutionOutput`, `SandboxConfig` | ✅ |
| `agent_smith/config.py` | loads `sandbox_template.json` into the model | ✅ |
| `agent_smith/agent/limits.py` | MBPP / SWE-bench limits from the subject | ✅ |
| `agent_smith/config.py` (`load_env_file`) | `.env` loader, stdlib only; real environment variables win | ✅ |
| `tests/test_models.py` | smoke tests for models and limits | ✅ |

### Sandbox (stage 2 — most important, it has its own exam script)

| Module | What it does | Status |
|--------|--------------|--------|
| `sandbox/restrictions.py` | safe builtins, allowlist import hook, AST check, path checks, network block, memory limit | ✅ |
| `sandbox/worker.py` | the isolated process: persistent namespace, streamed output, tool proxies, `final_answer` | ✅ |
| `sandbox/executor.py` | `Sandbox.execute()` — separate process, persistent state, timeout, RSS watchdog, tool bridge | ✅ |
| `sandbox/cli.py` | REPL `uv run sandbox [config.json]` works; `--mcp-stdio / --mcp-server` wired to the MCP client | ✅ |
| `tests/test_sandbox_security.py` | 7 tests mirroring `exam_sandbox.sh` + state / final_answer / SystemExit (MCP test uses a fake tool until the client exists) | ✅ |

Constraints: stdlib only, no RestrictedPython. `KeyboardInterrupt` / `SystemExit` must not
be swallowed. `final_answer` is not an MCP tool — it always lives in the sandbox itself.

### MCP

| Module | What it does | Status |
|--------|--------------|--------|
| `mcp_client/client.py` | client: stdio + streamable HTTP, dynamic discovery of tools/resources/prompts | ✅ |
| `mcp_client/manual.py` | manual generated from tool schemas (fed into the system prompt) | ✅ |
| `mcp_tools_mbpp.py` | MCP server: `run_tests(code, test_list)` (stdio and `--http`) | ✅ |
| `tests/test_mcp_client.py` | client against the real server over stdio + HTTP, and from inside the sandbox | ✅ |
| `mcp_tools_swebench.py` | MCP server: the 9 mandatory tools (fs / search / exec), repo path from `TESTBED_PATH`, eval script from `EVAL_SCRIPT_PATH` / `EVAL_SCRIPT` / `/eval.sh`. Docker mode (`SWEBENCH_CONTAINER`): runs on the host, copies itself into the container and executes each call there (`--call`, stdlib only); `run_command` activates the image's conda env; `run_tests` shows only the test section and undoes a half-applied test patch on timeout | ✅ |
| `tests/test_mcp_swebench.py` | every tool on a throwaway git repo + the server over MCP stdio | ✅ |

The system is tested against an **unknown** MCP server — nothing about tools may be hardcoded.

### Agent core

| Module | What it does | Status |
|--------|--------------|--------|
| `extraction/extractor.py` | parse the LLM response: ```python block, XML, Hermes JSON, ReAct → Python calls; every repair is reported back to the LLM | ✅ |
| `prompts/system.py` | system prompt: role, Thought/Code/Observation slots, MBPP section with a fail→fix example, SWE-bench section (locate → reproduce → fix → verify → submit), generated manual | ✅ |
| `agent/loop.py` | Thought → Code → Observation loop; limits enforced *before* they are hit (iterations, output via `max_tokens`, input via calibrated estimate, time via per-call timeouts); explicit feedback on every failure; optional history compaction (old observations shortened) and a wrap-up warning when a limit is close | ✅ |
| `agent/metrics.py` | collect `StepMetrics`, build `SolutionOutput` (failed LLM calls still counted in `total_requests`) | ✅ |
| `tests/test_extractor.py`, `tests/test_agent_loop.py` | every format; loop flow, feedback, limits and metrics with a scripted LLM and the real sandbox | ✅ |

### LLM layer

| Module | What it does | Status |
|--------|--------------|--------|
| `llm/base.py` | `LLMClient` / `LLMResponse` interface; per-call `max_tokens` and `timeout` | ✅ |
| `llm/key_pool.py` | several keys per provider, rotation on 429 / quota exhaustion | ✅ |
| `llm/openai_compatible.py` | `/chat/completions` client, retries, stop sequences, token accounting, time budget per call | ✅ |
| `llm/providers.py` | `--provider-url` → env var with its keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, …, fallback `LLM_API_KEY`) | ✅ |
| `tests/test_llm.py` | key pool, client against a local HTTP server | ✅ |

Keys come from the environment only (`OPENROUTER_API_KEY=key1,key2`); a hardcoded key fails the review.

### Agent CLIs

| Module | What it does | Status |
|--------|--------------|--------|
| `agent_mbpp/agent.py` | MBPP glue: MCP server → manual → sandbox (`test_list` predefined) → loop; rejects a `final_answer` that is not the required function | ✅ |
| `agent_smith/runner.py` | shared CLI: arguments, `.env`, SIGTERM → partial output + unwind, atomic `solution.json` | ✅ |
| `agent_mbpp/__main__.py` | CLI; always writes a valid `solution.json` (bad task, no key, LLM outage, SIGTERM), atomically | ✅ |
| `tests/test_agent_mbpp.py` | helpers, keys, `.env`, and the CLI end to end against a fake OpenAI-compatible provider (incl. SIGTERM) | ✅ |
| `agent_swebench/docker.py` | pull (amd64 on arm hosts), `docker run --rm … sleep <limit+120>`, removal by name in `finally`; the container destroys itself even after SIGKILL | ✅ |
| `agent_swebench/agent.py` | SWE-bench glue: container → MCP server in Docker mode → manual → sandbox → loop; rejects a non-diff `final_answer`; a run stopped by a limit keeps its patch in `solution` (`success: false`); `--disable-tools` for ablations | ✅ |
| `agent_swebench/__main__.py` | CLI on the shared runner; container removed on every exit path, SIGTERM included | ✅ |
| `tests/test_agent_swebench.py` | helpers, prompt, and the CLI end to end in a real container (fix, limit, disabled tools, missing image, SIGTERM — no container left behind); skipped without Docker | ✅ |
| `pyproject.toml` | `sandbox` script, build backend, `mcp` dependency (HTTP and `.env` are stdlib; Docker via its CLI) | ✅ |

### Documents and reports

| Artifact | Status |
|----------|--------|
| `README.md` (architecture, agent loop, sandbox design, tools, results; first line italic, 42 curriculum) | ⬜ empty |
| `BENCHMARK_REPORT.md` (≥5 models × ≥2 providers × ≥3 SWE-bench tasks + ablation + conclusions) | ⬜ |
| `solution.json` files backing the benchmark | ⬜ |

---

## Order of work

1. **Sandbox without MCP** — restrictions → executor → un-skip the security tests.
2. **MCP** — client (stdio), `mcp_tools_mbpp.py`, tool injection into the sandbox, the manual, then the HTTP transport and the `uv run sandbox` REPL.
3. **LLM layer** — key pool → OpenAI-compatible client with stop sequences and token counting.
4. **MBPP end-to-end** — extractor → prompt → loop → metrics → `agent_mbpp`. Target: `moulinette_eval validate mbpp` green on one task, then 4/5.
5. **SWE-bench** — the 9 tools + Docker plumbing + cleanup, debugged on `sympy__sympy-14711`, `sympy__sympy-13480`, `pydata__xarray-4629`. Target: 2/3.
6. **Benchmark and documents** — run the models, write the report, fill in the README.

Advice from the subject: first prove the whole thing works on the easiest task **without**
token/iteration limits, and only then tighten the constraints.

---

## Pass criteria

- MBPP 4/5, SWE-bench 2/3 (no retries during the exam)
- All limits respected: MBPP 10 iterations / 6k in / 1.5k out / 120 s · SWE-bench 30 / 300k / 10k / 900 s
- `exam_sandbox.sh` — all 7 tests
- Mandatory tools pass their independent tests
- No keys in the source, free tier only
- At the defense: a small live change to the agent (2–5 min) and a re-run on an MBPP task
