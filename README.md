# research-mas

Raw, transparent multi-agent research system built in Python 3.11+ with **Pydantic v2** schemas, **LangChain OpenAI (`langchain-openai`)** for self-hosted **vLLM** / OpenAI-compatible endpoints, **DuckDuckGo (`ddgs`)** + **`httpx` + `trafilatura`** for web research, and **SQLite + FTS5** for disk caching and cross-run knowledge persistence.

## Architecture (`system-design.excalidraw`)

1. **Query Classifier & Mode Override (`agents/classifier.py`)**: Routes queries via a cheap model tier (`simple` -> `single`, `compare` -> `pipeline`, `complex` -> `agentic`) or bypasses routing with `--mode` for controlled ablations.
2. **Three Research Execution Arms**:
   - **Single Agent (`agents/single_agent.py`)**: Bounded ReAct baseline calling search/fetch tools directly.
   - **Fixed Fan-Out Pipeline (`agents/pipeline.py`)**: LLM plans subtasks once; Python dispatches parallel `SearchSubagent`s deterministically.
   - **Agentic Orchestrator (`agents/orchestrator.py`)**: Bounded `plan -> spawn -> assess` loop with isolated-context parallel `SearchSubagent`s, checkpointing, and cross-run knowledge recall.
3. **Deterministic Control Layer (`control/`)**: Non-LLM guardrails enforcing token & USD cost budgets, concurrent & total subagent caps, round limits, per-call timeouts, exponential backoff retries, checkpoint/resume, and sentinel/signal kill switches.
4. **Tool Layer & Disk Cache (`tools/`)**: DuckDuckGo search + HTTP/Trafilatura extraction backed by a WAL-mode SQLite TTL disk cache.
5. **Memory (`memory/`)**: Atomic JSON `CheckpointStore` for mid-run resume and SQLite FTS5 `KnowledgeStore` for cross-run recall.
6. **Synthesis & Citation Verification (`agents/synthesizer.py`, `agents/citation.py`)**: Drafts the answer, then runs a dedicated post-synthesis `CitationAgent` with deterministic verification of `SourceDocument` IDs, inline `[n]` markers, claim support, and `citation_coverage`.
7. **Observability & Evaluation (`observability/`, `eval/`)**: JSONL `TraceLogger`, `FailureClassifier` taxonomy, `LLMJudge` rubric scorer, and multi-arm `EvalHarness` ablation comparison table.

## Quickstart

Install dependencies with `uv`:

```powershell
uv sync
```

Run offline with deterministic mocks (`--mock`):

```powershell
uv run python main.py run "What is SQLite FTS5?" --mode single --mock
uv run python main.py run "Compare vLLM vs SGLang" --mode pipeline --mock
uv run python main.py run "Analyze multi-agent failure modes" --mode agentic --mock
uv run python main.py knowledge-search "multi-agent"
uv run python main.py eval --dataset evals/sample_benchmark.json --arms auto,single,pipeline,agentic --mock
```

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
