# slmm — Small Language Models Matter
### Design Document · v0.1 · MVP Phase

---

| Field | Value |
|---|---|
| Status | Draft |
| Phase | MVP |
| Author | — |
| Target hardware | Apple Silicon (MLX) |
| Default model | Qwen3 9B (8-bit) |
| Last updated | March 2026 |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Hypothesis](#2-hypothesis)
3. [Goals & Non-Goals](#3-goals--non-goals)
4. [System Architecture](#4-system-architecture)
5. [LLM Pipeline](#5-llm-pipeline)
6. [Memory Layers](#6-memory-layers)
7. [Context Compression](#7-context-compression)
8. [RAG Design](#8-rag-design)
9. [Agent Loop & Tools](#9-agent-loop--tools)
10. [Alternatives Considered](#10-alternatives-considered)
11. [Risks & Open Questions](#11-risks--open-questions)
12. [Evaluation Plan](#12-evaluation-plan)

---

## 1. Overview

slmm is a CLI-based agentic coding tool built to prove that small language models (SLMs), running fully locally on consumer hardware, can match the coding quality of large frontier models (Claude Code, Cursor, Codex) — when augmented with aggressive context compression, layered memory, and multi-hop RAG.

The core insight is that SLMs do not fail because of raw capability — they fail because of **context starvation**. By engineering around this with purpose-built compression and retrieval pipelines, the gap closes significantly with only marginal extra latency. Since inference is local and free, additional LLM calls within the pipeline carry no marginal cost.

### Tech Stack Summary

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Inference | `mlx-lm` (Apple Silicon) |
| Agent orchestration | `pydantic-ai` |
| CLI | `typer`, `rich`, `click` |
| Vector store | `chromadb` |
| AST parsing | `tree-sitter` |
| Dependency management | `poetry` |
| Target model | Qwen3 9B (8-bit, MLX) |

---

## 2. Hypothesis

> **If context fed to an SLM is compressed to contain only task-relevant, high-signal information — via layered RAG retrieval, recursive compression, and structured memory injection — then the SLM can perform agentic coding tasks at a quality level comparable to frontier LLMs operating on raw context, with only a small increase in total LLM calls (which is acceptable given zero marginal inference cost on local hardware).**

### The Root Cause of SLM Underperformance

Most SLM failures in coding agents are not model-intelligence failures — they are **context failures**. Three categories explain the majority of degraded outputs:

#### 1. Context overflow
SLMs have small context windows (8k–32k tokens). Complex coding tasks with large repos, long conversation history, and tool outputs routinely exceed this limit, causing hard truncation and loss of critical state.

#### 2. Context dilution
Even within-window, raw context is full of noise — irrelevant files, boilerplate, stale conversation turns. The model attends weakly to signal buried in noise (the "lost-in-the-middle" problem).

#### 3. Missing task memory
Across turns, the model loses track of what has already been tried, what the user's patterns and preferences are, and what sub-tasks are outstanding.

### How slmm Addresses This

Instead of passing raw context, slmm constructs a **compressed, task-specific context budget** before each orchestrator call — ensuring the model only sees what it needs, at high information density.

---

## 3. Goals & Non-Goals

### Goals (MVP)

- Prove hypothesis: SLM + compression ≥ LLM baseline on eval set
- Build a working agent loop that can read, edit, and reason about a code repo
- Implement the 5-LLM pipeline (fetch → compress → orchestrate → continue → memory)
- Support 4 memory layers: repo context, user preferences, conversation events, task-specific state
- Ship basic tools: write code, execute terminal, list files, web search
- Differentiate chat mode vs agent mode clearly
- Evaluate on the `pydantic-ai-middleware` benchmark

### Non-Goals (MVP)

- Multi-model routing or model switching mid-session
- Non-Apple Silicon support (Linux/Windows MLX backend)
- Fine-tuning the SLM itself
- Multi-agent collaboration (LLM handoff for large code writes is noted but deferred)
- GUI / IDE plugin
- Cloud inference support
- Memory persistence across installs / sync
- ACID-compliant storage for memory

### Success Metrics (MVP)

| Metric | Target |
|---|---|
| Task pass rate on eval set | ≥ 80% |
| Tokens per orchestrator call | ≤ 5,000 |
| LLM call overhead vs baseline | < 3× |

---

## 4. System Architecture

slmm is structured as a layered system where the CLI is the entry point, the orchestrator is the reasoning core, and all persistent state lives in memory and vector stores. Each user turn in agent mode triggers a full pipeline cycle before a response is produced.

### Component Map

```
slmm/
├── cli/                     ← typer/rich entry points, mode switching
│   └── main.py              ← chat mode vs agent mode dispatch
├── orchestrator/
│   ├── agent.py             ← pydantic-ai agent, tool definitions
│   ├── context.py           ← context budget builder
│   └── pipeline.py          ← 5-LLM pipeline coordinator [TO BUILD]
├── memory/                  [TO BUILD]
│   ├── repo.py              ← AST + file index
│   ├── conversation.py      ← turn storage + event distillation
│   ├── user_prefs.py        ← user pattern extraction
│   └── task.py              ← current task state, todos
├── compression/             [TO BUILD]
│   ├── compressor.py        ← recursive summarization LLM
│   └── budget.py            ← token budget manager
├── rag/                     [TO BUILD]
│   ├── store.py             ← chromadb multi-collection
│   ├── retriever.py         ← multi-hop async retrieval
│   └── reranker.py          ← relevance scoring
└── utils/
    ├── model.py             ← MLXModelRunner
    └── prompts.py           ← prompt templates
```

### Mode Distinction

| | Chat mode | Agent mode |
|---|---|---|
| Memory layers | Conversation + user prefs only | All 4 layers |
| Tool use | None | Full tool loop |
| Repo indexing | None | AST + file index |
| Pipeline | Simplified (LLMs 1–2 only) | Full 5-LLM pipeline |
| Use case | Q&A, explanation, quick edits | Multi-step coding tasks |

---

## 5. LLM Pipeline

Every agent-mode turn runs through a chain of 5 specialized LLM calls, each with a narrow, well-defined purpose. Using dedicated single-purpose models for each stage keeps prompts tight and compression quality high.

All 5 stages reuse the same local model instance (Qwen3 9B) — they differ only in system prompt and task framing.

```
User query
    │
    ▼
┌─────────┐
│  LLM 1  │  Context Fetcher
│         │  Generates structured RAG queries from user query
│         │  + recent conversation events. Dispatches async.
└────┬────┘
     │  [retrieval results]
     ▼
┌─────────┐
│  LLM 2  │  Compressor
│         │  Compresses all retrieved context to token budget.
│         │  Recursive if input > 5k tokens.
└────┬────┘
     │  [compressed context ~4k tokens]
     ▼
┌─────────┐
│  LLM 3  │  Orchestrator
│         │  Main reasoning model. Tool-use loop.
│         │  Hard cap: 5000 output tokens.
└────┬────┘
     │  [partial output if hard cap hit]
     ▼
┌─────────┐
│  LLM 4  │  Mid-Task Compressor  [conditional]
│         │  Extracts actionable state from partial output.
│         │  Re-injects compressed continuation. Loops until done.
└────┬────┘
     │  [final response to user]
     ▼
┌─────────┐
│  LLM 5  │  Post-Turn Memory Updater  [async, non-blocking]
│         │  Distills turn into conversation event.
│         │  Extracts user preferences, task state changes, todos.
└─────────┘
```

### LLM 1 — Context Fetcher

Analyzes the user query and recent conversation events to generate a structured JSON array of retrieval requests across memory collections. Triggers all retrievals concurrently (async). Optionally performs multi-hop: inspects first-round results and issues follow-up queries to chase cross-file references.

### LLM 2 — Compressor

Receives all retrieved context chunks. Compresses to a strict token budget with **actionable pointers preserved** (function names, file paths, error messages, explicit user instructions). If input exceeds 5,000 tokens, runs recursive compression passes until output fits. See [Section 7](#7-context-compression) for details.

### LLM 3 — Orchestrator

The main reasoning model. Receives compressed context in the system prompt. Uses a pydantic-ai tool-use loop. Hard-capped at 5,000 output tokens. If the cap is reached mid-response, the partial output is forwarded to LLM 4.

### LLM 4 — Mid-Task Compressor *(conditional)*

Activates only when LLM 3 hits its hard cap mid-task. Extracts actionable state from the partial output (what was decided, what tools ran, what is still pending). Produces a compact continuation prompt injected back as system context. The orchestrator resumes. This loop continues until a valid terminal state is reached.

### LLM 5 — Post-Turn Memory Updater *(async)*

Runs after the response is delivered to the user — does not block. Recursively compresses the full turn into a conversation event. Extracts: (a) user preference signals, (b) task state changes, (c) new todos. Writes all back to the memory store asynchronously.

---

## 6. Memory Layers

Memory is the other half of the compression equation — what gets injected is as important as what gets compressed out. Four orthogonal layers cover the full information space needed for reliable agentic behavior.

### Layer 1 — Repo Context

| Property | Detail |
|---|---|
| Contents | All project files, AST per file (tree-sitter), function descriptions (from docstrings), import graph |
| Storage | Chroma collection: `repo_files`, `repo_symbols` |
| Indexed by | File path + symbol name |
| Refreshed | On file change (fs watch) |
| Token allocation | ~2,500 tokens (query-dependent RAG) |

### Layer 2 — User Preferences

| Property | Detail |
|---|---|
| Contents | Coding style patterns, preferred libraries/patterns, disliked patterns (from feedback), env preferences |
| Storage | JSON flat file |
| Updated by | LLM 5 post-turn |
| Token allocation | ~300 tokens (always injected, compressed) |

### Layer 3 — Conversation Memory

| Property | Detail |
|---|---|
| Contents | All raw turns (cold storage), distilled conversation events, relevance-indexed summaries |
| Storage | SQLite (raw turns) + Chroma collection: `conversation_events` |
| Indexed by | Semantic similarity |
| Injected | Top-k relevant events only via RAG |
| Token allocation | ~800 tokens (compressed) |

### Layer 4 — Task State

| Property | Detail |
|---|---|
| Contents | Current task description, sub-tasks attempted, active todos list, tool call history (this task) |
| Storage | In-memory JSON (session), persisted to disk on turn end |
| Injected | Always, in full (kept small by design) |
| Token allocation | ~400 tokens (uncompressed) |

### Context Budget Allocation

```
Total orchestrator context budget: ~4,000 tokens
├── Layer 4 — Task state:             ~400 tokens   [always, uncompressed]
├── Layer 2 — User preferences:       ~300 tokens   [always, compressed]
├── Layer 3 — Conversation events:    ~800 tokens   [top-k RAG, compressed]
└── Layer 1 — Repo context:         ~2,500 tokens   [query-dependent RAG, compressed]
```

---

## 7. Context Compression

Context compression is the core technical differentiator of slmm. Three complementary techniques are layered together, each operating at a different stage of the pipeline.

### Technique 1 — Recursive Summarization

Applied in LLM 2 and LLM 5. When retrieved context exceeds the compression input budget, it is split into chunks, each summarized independently, then the summaries are re-summarized until the output fits the target window.

Research basis: recursive summarization achieves measurable BLEU score improvements on long-context dialogue and remains coherent across multiple compression passes. The key constraint for code: **all symbol names, file paths, and error messages must be preserved verbatim** — these are non-compressible tokens.

```python
def compress_recursive(chunks: list[str], budget: int, model) -> str:
    if total_tokens(chunks) <= budget:
        return compress_once(chunks, model)
    mid = len(chunks) // 2
    left  = compress_recursive(chunks[:mid], budget // 2, model)
    right = compress_recursive(chunks[mid:], budget // 2, model)
    return compress_once([left, right], budget, model)
```

### Technique 2 — Threshold-Triggered Compression

Borrowed from the ACON (Agent Context Optimization) pattern: compression only triggers when context length exceeds a hard threshold. Below the threshold, raw content is passed directly. This avoids unnecessary compression overhead on short turns while hard-protecting the model from overflow on long ones.

```python
THRESHOLD_HISTORY     = 5000   # tokens before compressing conversation history
THRESHOLD_OBSERVATION = 2000   # tokens before compressing a single tool output
ORCHESTRATOR_HARD_CAP = 5000   # max output tokens for LLM 3
```

### Technique 3 — Query-Dependent Selective Retrieval

Rather than compressing everything uniformly, LLM 1 selects only what is relevant to the current query before compression is even applied. This aligns with findings from LCIRC research: query-dependent context modeling significantly outperforms uniform compression because compressing irrelevant content introduces noise, not signal.

### Actionable Pointer Preservation

A key requirement for all compression prompts: output must preserve all **actionable pointers** — function names, file paths, variable names, error messages, explicit user instructions. The LLM 2 system prompt explicitly instructs the model to retain these tokens verbatim even at high compression ratios. A compressed summary that loses a file path or a function name becomes useless to the orchestrator.

---

## 8. RAG Design

### Collection Layout

Three Chroma collections, all using the same embedding model:

| Collection | Contents | Metadata fields |
|---|---|---|
| `repo_files` | Chunked file content | `path`, `language`, `last_modified` |
| `repo_symbols` | Per-function/class bodies | `symbol`, `file`, `docstring`, `ast_type` |
| `conversation_events` | Distilled turn summaries | `session_id`, `timestamp`, `tags` |

### Retrieval Flow (LLM 1 output format)

LLM 1 outputs a structured JSON array of retrieval calls. All calls are dispatched concurrently. Results are gathered and passed to LLM 2.

```json
[
  {
    "collection": "repo_symbols",
    "query": "database connection setup",
    "top_k": 5
  },
  {
    "collection": "repo_files",
    "query": "config loading logic",
    "top_k": 3,
    "filter": { "language": "python" }
  },
  {
    "collection": "conversation_events",
    "query": "previous database errors",
    "top_k": 4
  }
]
```

### Multi-Hop Retrieval

Optional second pass: after the first retrieval round, LLM 1 inspects results and can emit a second round of targeted queries to follow cross-file references found in the first round (e.g., a function returns a type defined in another file). Bounded to **2 hops maximum** to control latency.

### Repo Indexing

On first run (or when files change), slmm indexes the repo:

1. `tree-sitter` parses all Python/JS/TS files into ASTs
2. Symbol-level chunks are extracted (function + class bodies)
3. Docstrings are parsed into natural language descriptions
4. Import graphs are traced for cross-file dependency resolution

This provides the highest-signal representation of a codebase for retrieval — far better than raw file chunking.

---

## 9. Agent Loop & Tools

### Agent Loop

The orchestrator runs a standard `pydantic-ai` tool-use loop. The loop continues until the model either outputs a final answer, calls no more tools, or hits the 5,000-token hard cap (triggering LLM 4 continuation).

```
LLM 3 call
    │
    ├─ tool call? ──→ execute tool ──→ observation ──→ loop
    │
    ├─ final answer? ──→ return to user
    │
    └─ hard cap hit? ──→ forward to LLM 4 ──→ compress ──→ re-enter loop
```

### MVP Tool Set

#### `write_code`
Writes or patches a file at a given path.
- Inputs: `path` (str), `content` (str), `mode` (enum: `overwrite | patch`)
- Returns: success/failure, new file hash
- Notes: patch mode uses unified diff format

#### `exec_terminal`
Runs a shell command in the project directory.
- Inputs: `command` (str)
- Returns: `stdout`, `stderr`, `exit_code`
- Timeout: 30 seconds
- Sandboxed to project root
- Observation compression: output > `THRESHOLD_OBSERVATION` tokens is compressed before adding to context

#### `list_files`
Lists files in a path with optional glob filter.
- Inputs: `path` (str), `glob` (str, optional)
- Returns: tree structure with file sizes and last-modified timestamps
- Does not read file content

#### `web_search`
Executes a web search query.
- Inputs: `query` (str), `top_k` (int, default 5)
- Returns: result snippets compressed to `THRESHOLD_OBSERVATION` before context injection
- Use cases: docs lookup, API references, error resolution

### Future: Code Writing Handoff *(post-MVP)*

For large code generation tasks (new files, major rewrites), the plan is to hand off to a specialized agent with a larger context window or smarter long-context handling. The tool interface is designed to accommodate a `delegate_to_writer` tool call. Out of MVP scope.

---

## 10. Alternatives Considered

### Alt 1 — Single large context window (no compression)

Simply pass everything into a large context. Works with GPT-4o or Claude Sonnet. Does not work with local SLMs (8k–32k window). Also: lost-in-the-middle degradation occurs even in large models when context is unfocused. **Rejected** — contradicts the core hypothesis.

### Alt 2 — Use a larger local model (70B+)

Running Qwen 72B or Llama 70B on Apple Silicon requires 80GB+ RAM. Inference is 3–8× slower. Defeats the "free on consumer hardware" premise. The goal is to make small models good, not to use big models locally. **Rejected.**

### Alt 3 — LLMlingua-style token pruning

LLMlingua and LLMlingua-2 compress prompts by pruning tokens with low perplexity scores — achieving up to 20× compression ratios. Strong technique, but requires a separate trained compressor model, adding another model weight to manage locally. Simpler to start with prompted recursive summarization that reuses the same model instance. **Deferred to v1.**

### Alt 4 — KV cache compression

Techniques like RCC compress context at the KV cache level (32× compression rates reported). Extremely powerful, but requires model-level modifications and is incompatible with `mlx-lm` out of the box. **Noted as a future research direction.**

### Alt 5 — LangChain / LlamaIndex as orchestration layer

Standard choice for RAG + agent pipelines. Rejected in favor of `pydantic-ai` because: (1) better native support for structured tool outputs, (2) less abstraction overhead makes the compression pipeline easier to instrument and debug, (3) already in the current codebase. **Rejected.**

---

## 11. Risks & Open Questions

### Risk Register

| Severity | Risk | Mitigation |
|---|---|---|
| 🔴 High | Compression quality degrades for code | Preserve all symbol names / paths verbatim in compression prompt. Test on code-specific benchmarks not just NL dialogue benchmarks. |
| 🔴 High | LLM 1 query generation quality is a single point of failure | Extensive prompt engineering. Fallback to keyword BM25 search if embedding similarity score is below threshold. |
| 🟡 Med | 5-LLM chain latency | LLM 5 runs async post-response. LLMs 1+2 can be merged if quality holds. Cache embeddings aggressively. |
| 🟡 Med | Memory store write/read race conditions | Write-ahead lock on `conversation_events` collection during retrieval turn. |
| 🟢 Low | Eval set coverage too narrow | Supplement pydantic-ai-middleware with hand-crafted tasks from the slmm repo itself. |

### Open Questions

1. Should LLM 1 (context fetcher) and LLM 2 (compressor) share the same model instance to reduce memory overhead, or run as separate calls?
2. What is the optimal compression ratio for repo context vs conversation events? Needs empirical tuning per task type.
3. Should multi-hop retrieval be triggered automatically or gated behind a confidence score from LLM 1?
4. How should mid-session file edits that invalidate the repo index be handled? (Incremental re-index vs full re-index on change)
5. When does task state (Layer 4) reset — per session, per explicit "new task" command, or automatically on topic shift detection?

---

## 12. Evaluation Plan

### Eval Set

- **Primary:** [`github.com/vstorm-co/pydantic-ai-middleware`](https://github.com/vstorm-co/pydantic-ai-middleware) — a suite of coding tasks against a real Python codebase.
- **Secondary:** Hand-crafted tasks against the slmm repo itself (dogfooding).

### Baselines

| Baseline | Description | Purpose |
|---|---|---|
| Baseline A — Raw SLM | Qwen3 9B, no pipeline, raw context | Shows unaugmented SLM capability floor |
| Baseline B — Frontier LLM | Claude Sonnet / GPT-4o via API, raw context | Sets the performance ceiling to target |

### Metrics

| Metric | Description |
|---|---|
| Task pass rate | Does the agent correctly complete the task? (primary metric) |
| Edit correctness | Do generated file edits produce passing tests? |
| Turns to completion | How many user turns needed per task? |
| Total LLM calls / task | Pipeline overhead measurement |
| Peak tokens / turn | Compression efficiency measurement |

### Iteration Loop

Run evals after each major pipeline component is added:

1. After context budget manager + LLM 2 compressor (compression baseline)
2. After full 5-LLM chain (pipeline overhead measurement)
3. After all 4 memory layers (memory contribution delta)
4. After RAG + multi-hop (retrieval quality delta)

Each eval run isolates the delta contribution of the new component.

---

*slmm design doc · v0.1 · Draft*