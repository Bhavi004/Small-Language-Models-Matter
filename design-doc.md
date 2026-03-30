# SLMM — System Design Document

**A CLI coding agent tuned for small language models**
**Version:** 0.2.0-draft
**Goal:** Make SLMs (2K–8K context) as useful for real coding work as Cursor or Claude Code with frontier models

---

## 1. Problem statement

Frontier coding agents (Claude Code, Cursor, Codex) assume 128K–200K context windows and $20+/month subscriptions. Developers running local SLMs on consumer hardware — Ollama, MLX, HuggingFace — get none of this. They get a chatbot that forgets what file it just read.

SLMM bridges this gap through aggressive context engineering: every token in the window earns its place. Rather than relying on massive context to brute-force coherence, SLMM uses a swarm of specialized agents, each with a tightly scoped context, coordinated by a planner that maintains the big picture through compression and memory.

### 1.1 Design principles

1. **Every token is expensive.** At 4K context, a JSON tool definition costs 15% of your budget. A raw file dump is suicide. Everything is compressed, shaped, and budgeted.

2. **Specialize, don't generalize.** One agent trying to plan, code, search, and remember will thrash a small context window. Five agents with focused 800-token contexts outperform one agent with a 4K context trying to do everything.

3. **Memory is the moat.** An SLM that remembers your project across sessions is more useful than a frontier model that starts fresh every time.

4. **Local-first, zero infrastructure.** No vector databases, no Docker, no cloud services. Python files, JSON on disk, and a single `pip install`. If you have Ollama running, you have everything you need.

5. **Transparent and editable.** Every memory, every compressed context, every plan is human-readable. You can open a file and see exactly what the agent knows, what it decided, and why.

---

## 2. Architecture overview

### 2.1 The swarm

SLMM is not a single agent. It is five specialized agents coordinated through a central orchestrator, each with a distinct role and a context window tuned to that role.

```
                          User Input
                              │
                              ▼
                    ┌───────────────────┐
                    │   Orchestrator    │ ── owns session state, routes between agents
                    └────────┬──────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
     ┌──────────────┐ ┌───────────┐ ┌──────────────────┐
     │ Memory Agent │ │   Brain   │ │ Context Compactor │
     │  retrieval   │ │  planning │ │   compression     │
     └──────┬───────┘ └─────┬─────┘ └────────┬─────────┘
            │               │                │
            │               ▼                │
            │     ┌───────────────────┐      │
            │     │ Execution Agent   │◄─────┘
            │     │ tools + coding    │
            │     └───────────────────┘
            │               │
            ▼               ▼
     ┌──────────────┐  Response
     │ Memory Agent │  to User
     │ consolidation│
     └──────────────┘
```

### 2.2 Agent roster

| Agent | Role | Context budget | Model |
|-------|------|---------------|-------|
| **Orchestrator** | Session state, routing, turn loop | Not an LLM agent — pure Python control flow | — |
| **Memory Agent** | Read: retrieve + evaluate. Write: extract + consolidate | ~1200 tokens | Same as main |
| **Brain** | Plan tasks, decompose, evaluate progress, decide next step | ~2000 tokens | Same as main |
| **Execution Agent** | Execute a single task using tools. One task at a time, focused context. | ~2500 tokens | Same as main |
| **Context Compactor** | Compress reasoning, tool output, loop history, memory payloads | ~1500 tokens | Same as main |
| **Response Formatter** | (Existing) Restructure raw output into clean markdown | ~1000 tokens | Same as main |

All agents share the same underlying model (Ollama / MLX / HuggingFace) resolved by the existing `ModelProvider`. The specialization happens at the prompt level, not the model level.

---

## 3. Token economics

This is the section that makes or breaks the system. Everything flows from the context budget.

### 3.1 Why YAML everywhere

EFFGEN principle: YAML avoids braces, quotes, and commas. For tool definitions, this saves 28–34% of tokens vs JSON. For a 4K window, that is 280–340 tokens — enough for two extra memories or a full file summary.

All inter-agent communication, memory payloads, tool configs, and structured LLM outputs use YAML. The only JSON in the system is the persistence layer (on-disk storage).

### 3.2 Budget allocation (4K context example)

Each agent gets a different budget split because their jobs are different:

**Brain (planning):**

| Slot | Tokens | Content |
|------|--------|---------|
| System prompt | ~250 | Role, constraints, decomposition strategies |
| Memory payload | ~400 | Evaluated memories from Memory Agent |
| Session context | ~350 | Compressed history of what's happened so far |
| User query | ~200 | The current request |
| Response budget | ~800 | Todo list, task decomposition, strategy selection |
| **Total** | **~2000** | |

**Execution Agent (single task):**

| Slot | Tokens | Content |
|------|--------|---------|
| System prompt | ~200 | Role, current task instruction from Brain |
| Tool definitions (YAML) | ~400 | Only the tools relevant to this task |
| Compressed codebase context | ~400 | Relevant files, summaries, not raw dumps |
| Task-specific memory | ~200 | Direct lookups the Brain flagged as relevant |
| Response + tool calls | ~1300 | Actual coding work |
| **Total** | **~2500** | |

**Memory Agent (retrieval):**

| Slot | Tokens | Content |
|------|--------|---------|
| System prompt | ~200 | Retrieval strategy selection |
| Query + task context | ~200 | What to search for |
| Retrieved candidates | ~400 | Top-K raw results for evaluation |
| Evaluation output | ~400 | Confidence-rated filtered list |
| **Total** | **~1200** | |

### 3.3 Dynamic tool loading

Not every tool is needed for every task. The Brain's task decomposition tags each task with the tool families it needs. The Execution Agent only loads those tool definitions into its context:

- Editing a file? Load `FileSystemTool` definitions only (~120 tokens YAML)
- Running tests? Load `ShellTool` only (~60 tokens YAML)
- Researching an API? Load `WebResearchTool` only (~80 tokens YAML)
- Full exploration? Load all four (~400 tokens YAML)

This is the single biggest token savings after YAML itself. Claude Code and Cursor load every tool definition every turn regardless. SLMM loads only what the current task requires.

---

## 4. The Brain

### 4.1 Responsibilities

The Brain is the strategic layer. It never touches files, never runs commands, never writes code. Its sole job is to think clearly about what needs to happen and in what order.

Given the user query + evaluated memories + session context, the Brain produces:

1. **Task decomposition** — break the query into discrete, actionable tasks
2. **Dependency analysis** — which tasks depend on which
3. **Strategy selection** — how to execute the tasks
4. **Per-task context slicing** — what subset of context each task needs

### 4.2 Decomposition strategies

Based on the dependency graph, the Brain selects one of four strategies:

**Parallel:** Independent subtasks with no data dependencies. Example: "search for how three different libraries handle auth" → three parallel search tasks. The Orchestrator dispatches them concurrently (asyncio.gather on multiple Execution Agent runs) and collects results.

**Sequential:** Linear chain where each task's output feeds the next. Example: "refactor the auth module" → read current code → plan changes → write new code → run tests → fix failures. The Orchestrator runs tasks one at a time, feeding each result into the next.

**Hierarchical:** For high-complexity requests (Brain assigns a complexity score; threshold > 8.0). A manager task breaks the work into sub-plans, each sub-plan is a sequential or parallel batch. Example: "migrate the project from Express to Fastify" → manager identifies 6 modules to migrate → each module is a sequential sub-plan → sub-plans can run in parallel where modules are independent.

**Single:** The request is simple enough for one Execution Agent call. No decomposition needed. Most questions, simple edits, and quick lookups hit this path.

### 4.3 The Brain ↔ Execution loop

```
Brain produces task list
    │
    ├─── Task 1 ──► Execution Agent ──► Result ──► Compress ──► Brain
    │                                                              │
    │    Brain evaluates: success? adjust plan? ask human?         │
    │                                                              │
    ├─── Task 2 ──► Execution Agent ──► Result ──► Compress ──► Brain
    │                                                              │
    ├─── ...                                                       │
    │                                                              │
    └─── Task N ──► Execution Agent ──► Result ──► Compress ──► Brain
                                                                   │
                                                          All todos complete
                                                                   │
                                                                   ▼
                                                            Final response
```

After each task completes, the Brain receives a compressed summary (not the full execution trace) and decides:
- **Next task** — proceed to the next todo
- **Adjust plan** — modify remaining tasks based on what was learned
- **Retry** — task failed, retry with adjusted instructions
- **Ask human** — ambiguity or risk too high, surface a question to the user
- **Complete** — all todos done, produce final response

This loop continues until the Brain marks all todos as resolved. The Orchestrator enforces a maximum iteration count (configurable, default 20) to prevent infinite loops.

### 4.4 Brain templates

```yaml
# brain-plan.j2
You are the planning agent for a coding assistant. You ONLY plan — you never
write code, run commands, or edit files.

# Current project context
{{ compressed_session_context }}

# Relevant memories from previous sessions
{{ memory_payload }}

# User request
{{ user_query }}

Produce a YAML task plan:
- Assign a complexity score (1–10)
- Select a strategy: single | sequential | parallel | hierarchical
- List tasks, each with:
    - id: short identifier
    - instruction: what the execution agent should do (be specific)
    - tools_needed: which tool families are required
    - depends_on: list of task IDs this depends on (empty for independent tasks)
    - context_keys: which memory keys or file paths the execution agent needs
    - expected_outcome: what success looks like
```

```yaml
# brain-evaluate.j2
You are evaluating the result of a completed task.

# Original plan
{{ current_plan }}

# Completed task
{{ task_id }}: {{ task_instruction }}

# Compressed result
{{ compressed_result }}

# Remaining todos
{{ remaining_tasks }}

Decide:
- action: next | adjust | retry | ask_human | complete
- If adjust: describe the changes to the remaining plan
- If retry: describe what went wrong and how to retry differently
- If ask_human: formulate a clear question
- If complete: produce the final response summary
```

---

## 5. The Execution Agent

### 5.1 Responsibilities

The Execution Agent is the hands. It receives a single, focused task from the Brain and executes it using the available tools. It does not know about the overall plan — it only sees its current task and the context the Brain selected for it.

This scoping is deliberate. An SLM trying to hold the full plan + all file contents + all tool definitions will thrash. The Execution Agent sees only what it needs for the current task, leaving maximum context for actual reasoning about the code.

### 5.2 Tool families (existing, unchanged)

| Tool | Functions | Token cost (YAML) |
|------|-----------|-------------------|
| FileSystemTool | `read_file`, `write_file`, `edit_file`, `list_files` | ~120 |
| ShellTool | `execute_command` | ~60 |
| SearchTool | `search_files` (regex) | ~80 |
| WebResearchTool | `web_research` → delegates to WebResearchAgent | ~80 |

All tools continue to use the existing `ToolRuntimeContext` and `compress_if_large()` pipeline. No changes needed to the tool implementations.

### 5.3 Execution template

```yaml
# execution-task.j2
You are a coding agent executing a single task. Focus only on this task.

# Task
{{ task_instruction }}

# Expected outcome
{{ expected_outcome }}

# Relevant context
{% if memory_slice %}
# From project memory
{{ memory_slice }}
{% endif %}

{% if file_context %}
# Relevant file contents (compressed)
{{ file_context }}
{% endif %}

Complete this task using the available tools. When finished, summarize
what you did and whether the expected outcome was achieved.
```

### 5.4 Execution with thinking management

The existing `ThinkingStreamParser` and reasoning compression pipeline carry over directly. If the Execution Agent's `<think>` block exceeds `MAX_REASONING_TOKENS` (~500), the Context Compactor interrupts, compresses, and retries — exactly as the current system works.

---

## 6. The Context Compactor

### 6.1 Responsibilities

The Context Compactor is the system's garbage collector. It ensures no agent ever overflows its context budget by compressing information before it becomes a problem.

### 6.2 Compression targets and strategies

The Compactor handles four distinct compression scenarios, each with its own template and goals:

**Reasoning compression** (existing: `context-compression.j2`)
- **Trigger:** `<think>` block exceeds `MAX_REASONING_TOKENS`
- **Goal:** Preserve the reasoning direction (what the agent was trying, what it concluded, what correction it made) while discarding the exploration that led there
- **Output:** `ReasoningCompressionOutput` (thoughts / next step / corrections)

**Tool output compression** (existing: `tool-output-compression.j2`)
- **Trigger:** Tool returns > 1000 tokens
- **Goal:** Extract only the information relevant to the user query and the agent's current intent. A 500-line file gets compressed to the 20 lines that matter.
- **Output:** Plain text summary
- **Three-tier strategy (existing):** Pass-through (≤500 tokens) → smart truncate (500–1000) → LLM compress (>1000)

**Loop history compression** (new: `loop-compression.j2`)
- **Trigger:** Accumulated Brain ↔ Execution exchanges exceed a threshold (~800 tokens)
- **Goal:** Compress the history of completed tasks into a running summary. The Brain needs to know what's been done and what was learned, not the blow-by-blow.
- **Output:** A compressed session context block that replaces the raw exchange history

**Memory payload compression** (new: `memory-compress.j2`)
- **Trigger:** Evaluated memory payload exceeds the Brain's memory token budget
- **Goal:** Preserve the most relevant and highest-confidence memories, compress the rest into a one-line summary with a pointer ("use memory_lookup for details")
- **Output:** A budget-fitted YAML payload

### 6.3 Compression template (loop history)

```yaml
# loop-compression.j2
You are compressing the execution history of a multi-step task.

# Completed tasks so far
{% for task in completed_tasks %}
- {{ task.id }}: {{ task.instruction }}
  result: {{ task.compressed_result }}
  outcome: {{ task.outcome }}
{% endfor %}

Produce a compressed summary that captures:
1. What has been accomplished
2. What was learned (discoveries, errors encountered, decisions made)
3. Current state of the codebase (what files were changed and why)
4. Any unresolved issues

Keep it under {{ target_tokens }} tokens. Use YAML.
```

---

## 7. The Memory Agent

### 7.1 Store architecture

Five Python dictionaries persisted as JSON files in `~/.slmm/memory/<project>/`:

| Store | Type | Purpose | Example key |
|-------|------|---------|-------------|
| `facts` | Semantic memory | Atomic declarative knowledge | `project.test_command`, `codebase.auth.uses_jwt` |
| `episodes` | Episodic memory | Compressed past interactions | `ep_20260321_refactor_auth` |
| `procedures` | Procedural memory | Learned behavioral patterns | `proc.always_run_tests_after_edit` |
| `relations` | Graph (adjacency list) | Entity relationships with temporal validity | `codebase.auth.middleware` → edges |
| `embeddings_cache` | Vectors | Precomputed embeddings for semantic search | Same keys as other stores |

Dot-separated key namespacing enables prefix scans: `store.get_prefix("codebase.auth.")` returns everything about the auth module.

Each entry carries metadata: `confidence` (0–1), `created_at`, `updated_at`, `access_count`, `tags`. Relations carry `valid_from` / `valid_until` for temporal reasoning.

### 7.2 Three retrieval modes

The Memory Agent decides which to trigger based on the query:

**Direct lookup** — O(1), exact key or prefix scan. Used when the agent knows what it's looking for ("what's the test command?").

**Semantic search** — Embed the query, cosine similarity against `embeddings_cache`, return top-K. Used for conceptual matches ("anything about authentication?" matches a fact stored as `codebase.auth.uses_jwt`). Local embedding via `sentence-transformers/all-MiniLM-L6-v2`, no API calls.

**Fuzzy/keyword search** — `rapidfuzz` token-set-ratio against all keys and values. Used for typos, abbreviations, partial names ("postgress" matches "postgres").

Result merging: normalize scores to 0–1, weighted blend (semantic 0.5, fuzzy 0.3, direct 0.2), dedup by key, return top-K above threshold.

### 7.3 Confidence-aware evaluation

Retrieved memories are NOT injected blindly. After retrieval, the Memory Agent passes candidates to the LLM for evaluation:

For each candidate, the LLM assesses:
- **Relevance** to the current query (high / medium / low / none)
- **Freshness** based on last update time (current / possibly_stale / likely_stale)
- **Trust** given the stored confidence score (trust / verify_before_use / ignore)

Only memories rated relevant + trustworthy enter the Brain's context. Memories flagged `verify_before_use` are included with a warning prefix. Irrelevant or untrustworthy memories are dropped.

### 7.4 Consolidation (write path)

Triggered at three points:
1. **End of task completion** — Memory Agent receives task summary, extracts new memories
2. **Mid-loop contradiction** — Execution Agent discovers stored memory is wrong, flags for update
3. **Explicit user correction** — User corrects the agent, immediate memory update

The consolidation pipeline:
1. LLM extracts candidate memories from the completed task
2. Semantic search finds top-3 similar existing memories per candidate
3. LLM arbitrates: **create** (new info), **update** (refines existing), **merge** (combine with existing), or **discard** (redundant or less reliable)
4. Store updates applied, embeddings recomputed, dirty stores persisted

### 7.5 Global vs. project memory

Two tiers, mirroring Claude Code's hierarchy:

```
~/.slmm/
├── global-memory/          # User preferences, cross-project knowledge
│   ├── facts.json          # "user.prefers_pnpm", "user.editor.vscode"
│   ├── procedures.json     # "proc.always_use_type_hints"
│   └── ...
└── memory/
    └── <project-hash>/     # Project-specific knowledge
        ├── facts.json      # "project.framework.fastapi", "codebase.auth.uses_jwt"
        ├── episodes.json
        ├── procedures.json
        ├── relations.json
        └── embeddings_cache.json
```

On retrieval, both tiers are searched. Project memory takes priority on conflicts. Global memory provides baseline user preferences that apply everywhere.

---

## 8. The Orchestrator

### 8.1 Responsibilities

The Orchestrator is the conductor. It is NOT an LLM agent — it's pure Python control flow. It owns the session state and routes between agents.

### 8.2 Per-turn flow

```python
async def run_turn(self, user_input: str):
    # 1. Memory retrieval
    memory_payload = await self.memory_agent.retrieve(
        query=user_input,
        task_context=self.session_context,
    )

    # 2. Brain planning
    plan = await self.brain.plan(
        query=user_input,
        memory=memory_payload,
        session_context=self.compressed_session_context,
    )

    # 3. Strategy dispatch
    if plan.strategy == "single":
        results = [await self._execute_task(plan.tasks[0])]
    elif plan.strategy == "sequential":
        results = await self._run_sequential(plan.tasks)
    elif plan.strategy == "parallel":
        results = await self._run_parallel(plan.tasks)
    elif plan.strategy == "hierarchical":
        results = await self._run_hierarchical(plan)

    # 4. Final response assembly
    response = await self.brain.synthesize(results, user_input)

    # 5. Memory consolidation
    await self.memory_agent.consolidate(
        task_summary=response.summary,
        files_touched=response.files_touched,
        decisions=response.decisions,
        outcome=response.outcome,
    )

    # 6. Format and display
    formatted = await self.formatter.format_response(user_input, response.text)
    self.display(formatted)
```

### 8.3 Sequential execution with Brain evaluation loop

```python
async def _run_sequential(self, tasks: list[Task]) -> list[TaskResult]:
    results = []
    remaining = list(tasks)

    while remaining and len(results) < self.max_iterations:
        task = remaining.pop(0)

        # Execute single task
        result = await self._execute_task(task)
        compressed = await self.compactor.compress_task_result(result)
        results.append(compressed)

        # Compress loop history if it's growing too large
        if self._loop_token_count(results) > LOOP_COMPRESSION_THRESHOLD:
            self.compressed_session_context = await self.compactor.compress_loop(results)

        # Brain evaluates and decides next action
        decision = await self.brain.evaluate(
            completed=compressed,
            remaining=remaining,
            session_context=self.compressed_session_context,
        )

        if decision.action == "next":
            continue
        elif decision.action == "adjust":
            remaining = decision.adjusted_tasks
        elif decision.action == "retry":
            remaining.insert(0, decision.retry_task)
        elif decision.action == "ask_human":
            answer = await self.input_handler.get_input(decision.question)
            remaining.insert(0, Task(instruction=f"User clarified: {answer}. {task.instruction}"))
        elif decision.action == "complete":
            break

    return results
```

### 8.4 Parallel execution

```python
async def _run_parallel(self, tasks: list[Task]) -> list[TaskResult]:
    # Group tasks by dependency level
    levels = self._topological_sort(tasks)

    results = []
    for level in levels:
        # All tasks in a level are independent — run concurrently
        level_results = await asyncio.gather(
            *[self._execute_task(t) for t in level]
        )
        results.extend(level_results)

    return results
```

### 8.5 Hierarchical execution

For complexity > 8.0, the Brain produces a manager plan that contains sub-plans. The Orchestrator runs each sub-plan through `_run_sequential` or `_run_parallel` based on its local strategy, then feeds results back to the Brain for cross-sub-plan coordination.

---

## 9. Session management

### 9.1 Session context

The Orchestrator maintains a rolling compressed context of the current session:

```python
class SessionState:
    session_id: str
    start_time: str
    turn_count: int
    compressed_context: str         # Running summary of everything so far
    active_plan: Plan | None        # Current Brain plan, if mid-execution
    working_dir: Path               # Project root
    files_modified: list[str]       # All files touched this session
    memory_dirty: bool              # Whether memory needs flushing
```

The `compressed_context` is updated after every Brain ↔ Execution loop by the Context Compactor. It never grows beyond ~500 tokens. This is what gets injected into every agent's system prompt as "what's happened so far."

### 9.2 Session logging (existing)

The existing `SessionLogger` continues to log every query, tool call, compression, and response as structured JSON. This provides the audit trail for debugging agent behavior.

### 9.3 Recovery

If a session crashes mid-execution, the Orchestrator can reconstruct state from:
1. The session log (what happened)
2. The memory store (what was learned)
3. Git status (what files were actually changed)

On restart, SLMM detects an incomplete session and offers to resume or discard.

---

## 10. Codebase awareness

### 10.1 The problem

Cursor and Claude Code scan your entire codebase and hold a project map in memory. With a 4K context window, you can't do that. But you can be surgically precise about what you load.

### 10.2 Project indexing (lightweight)

On first run in a project directory, SLMM builds a lightweight index:

**File tree** — a compressed representation of the project structure. Just paths + file sizes + last modified times. Stored as a single YAML block (~200–400 tokens for a typical project). This lives in project memory as `project.file_tree`.

**Entry points** — the Brain can request `list_files` to scan a directory, then ask the Execution Agent to `read_file` selectively. The key insight: don't read everything upfront. Read on demand, compress what you read, and store the compressed summary in memory for next time.

**Accumulated knowledge** — after the Execution Agent reads and works with files, the Memory Agent stores compressed summaries as facts: `codebase.auth.middleware` → "FastAPI middleware, checks JWT, uses PyJWT, 45 lines". Next time the Brain needs to reason about auth, it has the summary without re-reading the file.

### 10.3 Smart file context injection

When the Brain assigns a task that involves specific files, the Execution Agent's context is loaded with:

1. **Memory lookup first** — check if a compressed summary exists for the relevant files
2. **Read only if needed** — if no summary exists or the file has been modified since the summary was stored, read the file and compress it
3. **Targeted reads** — use `search_files` (regex) to find relevant code sections rather than loading entire files. A function definition is 20 tokens, the full file is 500.

This means the Execution Agent rarely sees a raw file dump. It sees a compressed summary, the specific function it needs to edit, and the test file that validates the change.

---

## 11. UX and CLI interface

### 11.1 Interactive mode (existing, enhanced)

The existing `InputHandler` with `prompt_toolkit` and `@file` autocomplete continues as the primary interface. Enhancements:

**Progress display during swarm execution:**
```
You: refactor the auth module to use middleware pattern

◐ Memory: retrieving relevant context...
  Found 3 relevant memories (auth patterns, test command, JWT dependency)

◐ Brain: planning tasks...
  Strategy: sequential (4 tasks)
  ├── 1. Read current auth implementation
  ├── 2. Write middleware wrapper
  ├── 3. Update route handlers
  └── 4. Run tests and fix failures

◐ Executing task 1/4: Read current auth implementation
  ├── read_file: src/auth.py
  └── read_file: src/routes.py

◐ Executing task 2/4: Write middleware wrapper
  ├── write_file: src/middleware/auth.py
  ...

✓ All tasks complete.
  Files modified: src/middleware/auth.py, src/routes.py
  Memory updated: 2 facts, 1 episode, 2 relations
```

**Mid-execution human-in-the-loop:**
When the Brain decides to ask the human, the prompt surfaces in the terminal with full context about what's happening and what information is needed.

### 11.2 Slash commands

```
/plan                  Show the Brain's current plan
/memory stats          Entry counts, disk size, last save
/memory search [query] Run semantic + fuzzy search
/memory list [store]   List all keys in a store
/memory get [key]      Print a specific entry
/memory forget [key]   Delete an entry
/context               Show current compressed session context
/tools                 List loaded tool definitions and their token costs
/cost                  Show token usage breakdown for the current session
/resume                Resume an interrupted session
/compact               Force context compression
/export                Export session log and memory as portable files
```

### 11.3 Non-interactive / headless mode

For CI integration or scripted usage:
```bash
slmm run "add input validation to the create_user endpoint" --headless --max-iterations 10
```

Runs the full swarm pipeline, outputs the result to stdout, exits. Memory consolidation still runs. Session log still written.

---

## 12. File structure

```
slmm/
├── main.py                          # Typer CLI entry point (existing)
├── agent/
│   ├── orchestrator.py              # MODIFIED — swarm loop replaces single-agent loop
│   ├── brain/
│   │   ├── __init__.py
│   │   ├── brain_agent.py           # PydanticAI agent — planning + evaluation
│   │   ├── planner.py               # Task decomposition, dependency analysis, strategy selection
│   │   ├── todo.py                  # TodoList data structure, status tracking
│   │   └── templates/
│   │       ├── brain-plan.j2
│   │       ├── brain-evaluate.j2
│   │       └── brain-synthesize.j2
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── execution_agent.py       # PydanticAI agent — single-task executor
│   │   └── templates/
│   │       └── execution-task.j2
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── store.py                 # MemoryStore — five dicts + CRUD
│   │   ├── types.py                 # TypedDict / dataclass definitions
│   │   ├── embeddings.py            # EmbeddingsCache — compute, store, search
│   │   ├── retrieval.py             # RetrievalEngine — semantic, fuzzy, direct + merge
│   │   ├── consolidation.py         # ConsolidationEngine — extract, conflict-check, arbitrate
│   │   ├── memory_agent.py          # PydanticAI agent — wraps retrieval + consolidation
│   │   ├── persistence.py           # JSON load/save with backup
│   │   └── templates/
│   │       ├── memory-retrieve.j2
│   │       ├── memory-evaluate.j2
│   │       ├── memory-consolidate.j2
│   │       ├── memory-inject.j2
│   │       └── memory-compress.j2
│   ├── context/
│   │   ├── context_engine.py        # MODIFIED — add loop compression
│   │   └── templates/
│   │       ├── context-compression.j2       # Existing
│   │       ├── tool-output-compression.j2   # Existing
│   │       └── loop-compression.j2          # NEW
│   ├── response_formatter.py        # Existing, unchanged
│   ├── tools/
│   │   ├── tool_context.py          # Existing, unchanged
│   │   ├── filesystem_tool.py       # Existing, unchanged
│   │   ├── shell_tool.py            # Existing, unchanged
│   │   ├── search_tool.py           # Existing, unchanged
│   │   └── web_research_tool.py     # Existing, unchanged
│   ├── web/
│   │   └── agent.py                 # Existing, unchanged
│   └── ui/
│       ├── tool_ui.py               # Existing, unchanged
│       ├── progress.py              # NEW — swarm progress display
│       └── input_handler.py         # Existing, enhanced with slash commands
├── config/
│   ├── constants.py                 # MODIFIED — add memory + swarm config
│   └── model_provider.py            # Existing, unchanged
├── utils/
│   ├── session_logger.py            # Existing, unchanged
│   ├── thinking_stream_parser.py    # Existing, unchanged
│   └── mlx_server.py               # Existing, unchanged
└── data/
    └── tool_definitions/            # YAML tool schemas (loaded dynamically)
        ├── filesystem.yaml
        ├── shell.yaml
        ├── search.yaml
        └── web_research.yaml
```

---

## 13. Configuration

```python
# config/constants.py additions

# === Swarm ===
MAX_ITERATIONS = 20                    # Max Brain↔Execution loops per turn
COMPLEXITY_THRESHOLD_HIERARCHICAL = 8.0 # Brain complexity score triggering hierarchical strategy
LOOP_COMPRESSION_THRESHOLD = 800       # Tokens before loop history gets compressed

# === Token Budgets (4K base, scale linearly with model window) ===
BRAIN_CONTEXT_BUDGET = 2000
EXECUTION_CONTEXT_BUDGET = 2500
MEMORY_CONTEXT_BUDGET = 1200
COMPACTOR_CONTEXT_BUDGET = 1500
MEMORY_PAYLOAD_BUDGET = 400            # Memory slice within Brain's budget
SESSION_CONTEXT_BUDGET = 500           # Compressed session history budget

# === Memory ===
MEMORY_DIR = Path("~/.slmm/memory/").expanduser()
GLOBAL_MEMORY_DIR = Path("~/.slmm/global-memory/").expanduser()
MEMORY_SIMILARITY_THRESHOLD = 0.4
MEMORY_FUZZY_THRESHOLD = 60
MEMORY_TOP_K = 5
RETRIEVAL_WEIGHTS = {"semantic": 0.5, "fuzzy": 0.3, "direct": 0.2}
FRESHNESS_WARN_DAYS = 30
FRESHNESS_STALE_DAYS = 90
CONSOLIDATION_CONFLICT_TOP_K = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
AUTO_SAVE_INTERVAL = 5
BACKUP_ON_SAVE = True

# === Dynamic Tool Loading ===
TOOL_DEFINITIONS_DIR = Path("data/tool_definitions/")
```

---

## 14. Implementation roadmap

### Phase 1 — Brain + Execution swarm (no memory yet)
Refactor the Orchestrator from single-agent to Brain + Execution loop. Implement sequential strategy only. Brain plans, Execution executes, results feed back. This is the core architectural change and should be validated before adding complexity.

**Milestone:** Multi-step tasks (read → edit → test) work end-to-end with compressed context passing between agents.

### Phase 2 — Dynamic tool loading + token budgeting
Move tool definitions to YAML files. Implement per-task tool loading based on Brain's `tools_needed` tags. Add token counting and budget enforcement. Validate that context stays within SLM limits.

**Milestone:** Execution Agent loads only relevant tools per task. Token usage measurably drops.

### Phase 3 — Memory store + retrieval (read path)
Build `MemoryStore`, persistence, embedding cache, and the three retrieval modes. Wire Memory Agent into the Orchestrator before the Brain. Implement confidence-aware evaluation.

**Milestone:** Agent retrieves relevant memories from past sessions and injects them into Brain context.

### Phase 4 — Memory consolidation (write path)
Build the consolidation pipeline: extract → conflict-check → arbitrate. Wire into the Orchestrator after task completion. Add mid-loop contradiction detection.

**Milestone:** Memories accumulate across sessions. Facts update when they change. Procedures emerge from repeated patterns.

### Phase 5 — Parallel + hierarchical strategies
Implement parallel dispatch (asyncio.gather), topological sort for dependency levels, and hierarchical manager-worker decomposition for complex tasks.

**Milestone:** "Migrate this module from X to Y" produces a multi-phase plan and executes sub-plans in parallel where possible.

### Phase 6 — Codebase awareness
Implement lightweight project indexing. Build the accumulated knowledge pattern where compressed file summaries get stored in memory. Add smart file context injection to the Execution Agent.

**Milestone:** After a few sessions, the agent has a compressed map of the codebase and rarely needs to re-read files it already understands.

### Phase 7 — UX polish
Swarm progress display, slash commands, non-interactive mode, session recovery. Token cost dashboard. Memory management CLI.

**Milestone:** Using SLMM feels like a responsive, informed coding assistant — not a chatbot that forgets.

---

## 15. How SLMM competes with frontier tools

| Capability | Claude Code / Cursor | SLMM approach |
|-----------|---------------------|---------------|
| **Context window** | 128K–200K, brute-force | 2K–8K, surgically compressed |
| **Codebase awareness** | Full project scan in context | Accumulated compressed summaries in memory |
| **Memory** | CLAUDE.md + auto memory (text files) | Structured stores + semantic search + confidence evaluation |
| **Planning** | Single agent, extended thinking | Brain agent with explicit decomposition strategies |
| **Execution** | Single agent, all tools loaded | Focused agent, dynamic tool loading, one task at a time |
| **Cost** | $20/mo subscription or API costs | Free (local SLM) or minimal API costs |
| **Privacy** | Cloud-dependent for some features | Everything local, nothing leaves your machine |
| **Transparency** | Opaque internal state | All memory and plans are human-readable files |

The honest gap: SLMM will not match Claude Code on raw intelligence for novel problems where the frontier model's reasoning ability is the bottleneck. But for the 80% of coding tasks that are pattern-matching, context-dependent, and repetitive across sessions — editing known codebases, running familiar workflows, applying established conventions — a well-tuned SLM with strong memory and focused context can close the gap significantly.

---

## 16. Open questions

1. **Model switching mid-swarm.** Should the Brain use a smarter (possibly larger) model for planning while the Execution Agent uses a faster, smaller model for tool calls? This is architecturally trivial (each agent gets its own `ModelProvider`) but raises questions about which model combinations actually help.

2. **Embedding model coupling.** If the user switches their main model, the existing embeddings remain valid (they come from a separate sentence-transformer). But should the Memory Agent's evaluation prompts be re-tuned per model family? SLMs from different families respond differently to the same evaluation template.

3. **When to go headless vs. interactive.** Should the Brain ever decide on its own that a task is safe enough to run without human confirmation? Or should there always be a confirmation step for destructive operations (file writes, shell commands)?

4. **Memory sharing across branches.** Git branch awareness — if you switch to a feature branch and the codebase structure changes, should memory be branch-scoped? Or is project-level memory always correct? For now: project-level, last-write-wins.

5. **Bootstrapping cold-start projects.** First session on a new project has zero memory. Should there be an explicit "learn this project" command that does an initial scan and seeds the memory stores? Or does organic accumulation through normal usage work well enough?