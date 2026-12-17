# research-mas

Transparent multi-agent & standalone-agent research system built in Python 3.11+ with **Pydantic v2** schemas, **LangChain OpenAI (`langchain-openai`)** for self-hosted **vLLM** / OpenAI-compatible endpoints, **DuckDuckGo (`ddgs`)** + **`httpx` + `trafilatura`** for web research, **SQLite + FTS5** for disk caching and cross-run knowledge persistence, and an interactive **FastAPI + React/Vite/Tailwind** UI for live execution, HITL review, and trace observability.

## Architecture

1. **Query Classifier & Mode Override (`agents/classifier.py`)**: Routes queries via a cheap model tier (`simple` -> `single`, `complex` -> `agentic`) or bypasses routing with `--mode` for controlled ablations.
2. **Two Execution Arms (`arms/`, `runtime/registry.py`)**:
   - **Standalone Single Agent (`arms/single.py`)**: Autonomous bounded ReAct loop with zero delegation to synthesis or citation LLMs. Equipped with progressive-disclosure **Skills** (`skills/builtin/*.md`) and working **Tools** (`web_search`, `web_fetch`, `knowledge_search`, `load_skill`, `manage_plan`, `scratchpad`, `inspect_source`, `verify_citations`), finalizing reports via pure-Python deterministic citation verification (`agents/citation_verifier.py`).
   - **Agentic Orchestrator (`arms/agentic.py`, `agents/orchestrator.py`)**: Bounded iterative `plan -> spawn -> assess` loop with isolated-context parallel `SearchSubagent`s, cross-run knowledge recall, `AnswerSynthesizer`, and LLM-backed `CitationAgent`.
3. **Layered Runtime (`runtime/`)**:
   - `AppServices` (`runtime/services.py`): long-lived config, LLM/search/fetch backends, SSRF guard, caches, stores, base `ToolPool`, and `SkillRegistry`.
   - `RunContext` (`runtime/context.py`): typed per-run container holding `TraceLogger`, `KillSwitch`, `ControlLayer`, `HITLManager`, `MiddlewarePipeline`, and least-privilege `bind_tools()`.
   - `ArmRegistry` (`runtime/registry.py`): extensible strategy registry keyed by `ExecutionMode`.
4. **Deterministic Control & Guardrails (`control/`, `middleware/`)**: Non-LLM guardrails enforcing token & USD cost budgets, concurrent & total subagent caps, round limits, per-call timeouts, exponential backoff retries, PII/SSRF/injection middleware, checkpoint/resume, and kill switches.
5. **Event-Driven Observability & Live HITL (`observability/`, `hitl/`)**: Sink-based `TraceLogger` (`JsonlFileSink` + `RunEventBus` SSE sink), `AsyncQueueReviewHandler` for live interactive approvals, `FailureClassifier` taxonomy, `LLMJudge` rubric scorer, and `EvalHarness`.
6. **Interactive Web UI (`api/`, `ui/`)**: FastAPI + SSE backend paired with a React + TypeScript + Vite + Tailwind console for live single/agentic execution, interactive HITL review, trace waterfall inspection, citation grounding viewer, skills/tools catalog, FTS5 knowledge search, and eval reports.

## Quickstart

Install dependencies with `uv`:

```powershell
uv sync
```

Run offline with deterministic mocks (`--mock`):

```powershell
uv run python main.py run "What is SQLite FTS5?" --mode single --mock
uv run python main.py run "Compare vLLM vs SGLang" --mode agentic --mock
uv run python main.py knowledge-search "multi-agent"
uv run python main.py eval --dataset evals/sample_benchmark.json --arms auto,single,agentic --mock
```

## Interactive Web UI & Trace Console

Start the FastAPI backend (port `8000`) and Vite React dev server (port `5173`):

```powershell
# Terminal 1: API + SSE backend
uv run python main.py serve --mock --port 8000

# Terminal 2: React/Vite frontend
cd ui
npm install
npm run dev
```

Or launch both services together in Docker:

```powershell
docker compose up --build
```

Then open `http://localhost:3000` (Docker) or `http://localhost:5173` (Vite dev).

## Self-Hosted vLLM Setup

Start an OpenAI-compatible vLLM server (for example, Qwen2.5-7B-Instruct):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --api-key EMPTY
```

Copy `.env.example` to `.env` and configure `VLLM_BASE_URL` / `VLLM_MODEL` (plus optional per-role overrides like `RESEARCH_MAS_CHEAP_MODEL` or `RESEARCH_MAS_ORCHESTRATOR_MODEL`), then run live queries without `--mock`:

```powershell
uv run python main.py run "Compare vLLM PagedAttention vs SGLang RadixAttention"
uv run python main.py inspect-trace <run_id>
uv run python main.py resume <run_id>
uv run python main.py kill --run-id <run_id>
```

## Running Tests

```powershell
uv run pytest -v
```
