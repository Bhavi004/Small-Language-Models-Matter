# SLMM — Small Language Models Matter

A CLI-based agentic coding assistant that proves small language models (1.7B–9B parameters) running on consumer hardware can match frontier coding agents through aggressive context compression, layered multi-hop memory, and RAG-based retrieval.

## Architecture

SLMM uses a **five-agent swarm** orchestrated by a central coordinator:

```
User Query
  │
  ▼
Orchestrator ──→ Memory Agent (retrieve relevant memories)
  │
  ├─ Simple query? ──→ Execution Agent (direct)
  │
  └─ Complex task? ──→ Brain Agent (plan decomposition)
                          │
                          ▼
                       TodoList (sequential / parallel / hierarchical)
                          │
                          ▼
                       Execution Agent (per-task, with tools)
                          │
                          ▼
                       Brain Agent (evaluate → next / adjust / retry / complete)
                          │
                          ▼
                       Context Engine (compress results)
                          │
                          ▼
                       Memory Agent (consolidate learned knowledge)
                          │
                          ▼
                       Response Formatter → User
```

| Agent | Role | Context Budget |
|-------|------|----------------|
| **Orchestrator** | Session routing, turn loop, strategy dispatch | N/A (pure Python) |
| **Brain** | Task decomposition, planning, evaluation | 2,000 tokens |
| **Execution** | Single task execution with tools | 2,500 tokens |
| **Memory** | 3-mode retrieval + LLM evaluation + consolidation | 1,200 tokens |
| **Context Engine** | Reasoning/tool output/loop compression | 1,500 tokens |

## Key Features

### Aggressive Context Compression
Designed for 4K–8K context windows. Every agent stage has a strict token budget. The Context Engine compresses reasoning chains, tool outputs, and loop history using three strategies:
- **Passthrough** (< 500 tokens)
- **Smart truncation** (500–1000 tokens)
- **LLM compression** (> 1000 tokens)

### Layered Multi-Hop Memory
Four memory stores with confidence tracking, temporal validity, and access counters:
- **Facts** — project knowledge (`project.test_command = "pytest -v"`)
- **Episodes** — compressed interaction summaries
- **Procedures** — learned behavioral patterns with triggers
- **Relations** — entity relationships with validity windows

Retrieval uses three modes with weighted scoring:
```
combined_score = semantic(0.5) + fuzzy(0.3) + direct(0.2)
```
Embeddings via `all-MiniLM-L6-v2` (384-dim) with TF-IDF fallback.

### Dynamic Tool Loading
Tools are loaded per-task based on Brain's `tools_needed` list. Only loads what's required, saving context tokens:
- **Filesystem** — `read_file`, `write_file`, `edit_file`, `list_files`
- **Shell** — `execute_command` (sandboxed, with timeout)
- **Search** — regex search across project files
- **Web Research** — autonomous sub-agent with browser automation (Playwright)

### Strategy Dispatch
Brain selects execution strategy based on task complexity:
- **Single** — direct execution, no planning overhead
- **Sequential** — dependency-aware task chain with Brain evaluation between steps
- **Parallel** — independent tasks run concurrently via `asyncio.gather`
- **Hierarchical** — topological grouping of complex dependency graphs

## Tech Stack

- **PydanticAI** — agent framework with typed tools (`FunctionToolset`, `CombinedToolset`)
- **Ollama / MLX / HuggingFace** — model backends (default: `qwen3:1.7b` via Ollama)
- **sentence-transformers** — local embeddings (`all-MiniLM-L6-v2`)
- **rapidfuzz** — fuzzy matching for memory retrieval
- **Playwright** — headless browser for web research
- **Jinja2** — prompt templates for all agent stages
- **Rich** — terminal UI with progress indicators
- **Typer** — CLI framework

## Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) running locally with a model pulled (default: `qwen3:1.7b`)

### Installation

```bash
# Clone
git clone https://github.com/Bhavi004/slmm.git
cd slmm

# Install dependencies
pip install poetry
poetry install

# Pull the default model
ollama pull qwen3:1.7b

# Install Playwright browsers (for web research)
playwright install chromium
```

### Usage

```bash
# Interactive mode
slmm

# Single query (headless)
slmm run "Refactor the auth module to use dependency injection"

# With options
slmm run --max-iterations 10 "Read pyproject.toml and list dependencies"
```

## Configuration

All settings in [`slmm/constants.py`](slmm/constants.py):

| Setting | Default | Description |
|---------|---------|-------------|
| `MODEL_PROVIDER` | `ollama` | `ollama` / `mlx` / `huggingface` |
| `MODEL_NAME` | `qwen3:1.7b` | Model identifier |
| `MAX_ITERATIONS` | `20` | Max Brain↔Execution loops per turn |
| `BRAIN_CONTEXT_BUDGET` | `2000` | Token budget for Brain agent |
| `EXECUTION_CONTEXT_BUDGET` | `2500` | Token budget for Execution agent |
| `MEMORY_TOP_K` | `5` | Max memories retrieved per query |
| `MEMORY_SIMILARITY_THRESHOLD` | `0.4` | Minimum semantic similarity |

## Project Structure

```
slmm/
├── main.py                 # CLI entry point (Typer app)
├── constants.py            # All configuration
├── agent/
│   ├── orchestrator.py     # Swarm coordinator + strategy dispatch
│   ├── response_formatter.py
│   ├── brain/
│   │   ├── brain_agent.py  # Planning + evaluation + synthesis
│   │   ├── planner.py      # YAML parsing for plans/decisions
│   │   └── todo.py         # TodoList, TodoItem, BrainPlan
│   ├── execution/
│   │   └── execution_agent.py  # Single-task executor with streaming
│   ├── memory/
│   │   ├── memory_agent.py     # High-level retrieve + consolidate
│   │   ├── store.py            # JSON-file persistence layer
│   │   ├── retrieval.py        # 3-mode retrieval engine
│   │   ├── embeddings.py       # Embeddings cache + search
│   │   ├── consolidation.py    # Post-task memory extraction
│   │   └── types.py            # MemoryEntry, EpisodeEntry, etc.
│   ├── context/
│   │   └── context_engine.py   # Reasoning/tool/loop compression
│   ├── tools/
│   │   ├── filesystem.py       # File read/write/edit/list
│   │   ├── shell.py            # Command execution
│   │   ├── search.py           # Regex file search
│   │   ├── web.py              # Web research tool
│   │   ├── loader.py           # Dynamic tool loading from YAML
│   │   └── tool_context.py     # Runtime context + compression
│   ├── web/
│   │   ├── agent.py            # Autonomous web research sub-agent
│   │   └── browser.py          # Playwright browser session
│   └── ui/
│       └── progress.py         # Terminal progress display
├── templates/                  # Jinja2 prompt templates
├── data/tool_definitions/      # YAML tool metadata
├── utils/
│   ├── model.py                # Model provider factory
│   ├── logger.py               # Structured JSON session logging
│   ├── prompt_utils.py         # Template rendering
│   └── metrics.py              # Usage extraction
└── cli/                        # CLI commands (add, ls, tree, etc.)

tests/                          # 197 tests covering all layers
```

## Testing

```bash
# Run all tests (197 tests)
pytest tests/ -v

# Run pipeline integration tests only
pytest tests/test_pipeline.py -v

# Run specific test module
pytest tests/test_memory.py -v
```

Test coverage includes:
- Brain planning YAML parsing and TodoList workflows
- Memory store persistence, retrieval, embeddings, and lifecycle
- Filesystem/Shell/Search tool execution
- Context engine compression passthrough
- Orchestrator E2E with mocked LLM (simple + complex queries)
- Logging, UI progress, CLI commands, constants validation

## Memory Storage

Memories persist to `~/.slmm/memory/<project_hash>/` (project-scoped) and `~/.slmm/global-memory/` (cross-project). JSON files, no database required.

## Logging

Structured JSON logs per session at `~/.slmm/logs/sessions/YYYYMMDD/`. Tracks LLM requests, tool calls, compressions, agent decisions, and cumulative token usage.

## License

MIT