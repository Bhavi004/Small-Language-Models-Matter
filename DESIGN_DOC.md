# remember v3

**Agentic memory with multi-hop retrieval for LLM agents.**

---

## 1. Design thesis

Retrieval is not search. It's reasoning.

Every competitive memory system — Mem0, Zep, Supermemory — treats retrieval as a function: query in, memories out. One pass, best effort. This fails on exactly the questions that matter most: multi-hop queries that require connecting information across sessions, temporal queries that require understanding what changed and when, and preference queries that require inferring patterns from scattered evidence.

`remember` treats retrieval as **a reasoning loop**. The Memory Agent receives a query, decomposes it into information needs, searches, evaluates what it found, identifies what's still missing, searches again with targeted follow-up queries, traverses entity links for multi-hop connections, and only returns results when the evidence gap is closed — or the iteration budget is exhausted.

The key efficiency insight: the reasoning is done by the LLM (1 agent call), but the hops themselves are pure computation — cosine similarity, dictionary lookups, graph traversals. Multi-hop doesn't mean multi-LLM-call.

### 1.1 Architectural influences

| System | Key idea borrowed | How we adapt it |
|--------|-------------------|-----------------|
| **A-MEM** (NeurIPS 2025) | Atomic notes with dynamic linking, Zettelkasten | Memory entries are atomic notes with LLM-generated attributes; links emerge from shared entities and attributes |
| **MemR³** (Dec 2025) | Evidence-gap tracker, retrieve→reflect→answer router | Memory Agent maintains an explicit gap state: "what I know" vs "what I still need" |
| **PRIME** (Oct 2025) | System 1 / System 2 dual-process | Simple queries → fast path (direct lookup, no reasoning). Complex queries → full agentic loop |
| **PRISM** (Oct 2025) | Precision-recall iterative separation | After broad retrieval, prune noise (precision), then check for missing evidence (recall), iterate |
| **MemSearcher** (Nov 2025) | Compact memory state updated after each retrieval | The agent's working context is a running summary, not an accumulation of all search results |

### 1.2 Constraints

- **Single Python file** as the persistence layer. No databases.
- **Zero-infrastructure.** Dependencies: `sentence-transformers`, `rapidfuzz`. Nothing else.
- **1 LLM call for retrieval** on complex queries, 0 on simple ones.
- **Local-first.** Embeddings computed locally. No cloud APIs required.
- **Framework-agnostic SDK.** Works with PydanticAI, LangGraph, raw Python, or via MCP.

---

## 2. The note-based memory model

### 2.1 Why notes, not dictionaries

v2 used separate dictionaries for facts, preferences, procedures, etc. The research is clear: this separation creates artificial boundaries that block multi-hop reasoning. A-MEM's core insight is that all memories should be **atomic notes** in a single interconnected network, with type being an attribute of the note, not a separate store.

`remember` uses a unified note store. Every memory — whether it's a fact, a preference, an event, a procedure, or a belief — is a note with the same structure, differentiated by its `kind` attribute. Notes link to other notes. The network of links IS the knowledge graph.

### 2.2 Note structure

```python
Note = {
    "id": str,                         # "note_20260324_143201_001"
    "kind": str,                        # "fact" | "event" | "preference" | "procedure" |
                                        # "belief" | "episode_summary"
    "content": str,                     # The core information (atomic — one idea per note)
    "context": str,                     # LLM-generated contextual description (richer than content)
    "keywords": list[str],              # LLM-generated key concepts
    "tags": list[str],                  # LLM-generated categorical tags
    "entities": list[str],              # Entity references (file paths, module names, concepts)
    "links": list[str],                 # IDs of related notes (bidirectional)
    "versions": list[VersionEntry],     # Temporal versioning (for facts/preferences)
    "confidence": float,                # 0.0–1.0
    "source_events": list[str],         # IDs of events this was derived from
    "created_at": str,                  # ISO timestamp
    "updated_at": str,
    "last_accessed": str,
    "access_count": int,

    # Kind-specific fields (present only when relevant)
    "strength": float | None,           # Preference strength (0–1)
    "action_types": list[str] | None,   # When this preference applies
    "applies_when": str | None,         # Procedure trigger condition
    "success_rate": float | None,       # Procedure track record
    "valid_from": str | None,           # Temporal validity start
    "valid_until": str | None,          # Temporal validity end (None = current)
    "staleness_risk": str | None,       # "low" | "medium" | "high"
}

VersionEntry = {
    "value": str,
    "confidence": float,
    "timestamp": str,
    "valid_until": str | None,
    "source": str,                      # Event ID or session ID
}
```

### 2.3 Example notes and their links

```
┌─────────────────────────────────────────────────────────┐
│ note_001 (fact)                                         │
│ content: "Auth uses JWT via PyJWT middleware pattern"    │
│ entities: ["codebase.auth", "dependency.pyjwt"]         │
│ links: [note_002, note_003, note_007]                   │
└──────────────┬──────────────────────────┬───────────────┘
               │                          │
    ┌──────────▼──────────┐    ┌──────────▼──────────┐
    │ note_002 (fact)     │    │ note_003 (fact)     │
    │ "PyJWT version      │    │ "Auth timeout is    │
    │  >=2.8 required"    │    │  read from config"  │
    │ links: [note_001]   │    │ links: [note_001,   │
    └─────────────────────┘    │         note_004]   │
                               └──────────┬──────────┘
                                          │
                               ┌──────────▼──────────┐
                               │ note_004 (event)    │
                               │ "User fixed auth    │
                               │  timeout - was 30s  │
                               │  hardcoded, now     │
                               │  reads from config" │
                               │ links: [note_003]   │
                               └──────────┬──────────┘
                                          │
                               ┌──────────▼──────────┐
                               │ note_007 (procedure)│
                               │ "After touching     │
                               │  auth, always run   │
                               │  test_auth.py"      │
                               │ links: [note_001,   │
                               │         note_005]   │
                               └─────────────────────┘
```

Multi-hop in action: query "what dependencies does the auth module need?" → find note_001 (auth uses JWT) → follow link to note_002 (PyJWT >=2.8) → follow link to note_003 (timeout from config) → follow link to note_004 (the event where this was discovered). Four hops, all dictionary lookups. Zero LLM calls for the traversal itself.

### 2.4 Dynamic link generation

When a new note is created, `remember` establishes links through three mechanisms:

**Mechanism 1 — Entity overlap (no LLM)**
If two notes share entities in their `entities` list, they're linked. This is a set intersection operation on dictionary keys.

```python
def find_entity_links(new_note: Note) -> list[str]:
    links = []
    for existing_id, existing_note in NOTES.items():
        if set(new_note.entities) & set(existing_note.entities):
            links.append(existing_id)
    return links
```

**Mechanism 2 — Semantic similarity (no LLM)**
Compute cosine similarity between the new note's embedding and all existing embeddings. Notes above a threshold (default 0.75) are candidates for linking. This is higher than the retrieval threshold (0.4) because links should represent strong relationships, not loose associations.

**Mechanism 3 — LLM-determined linking (1 call, batched with note creation)**
When the note is created (which already costs 1 LLM call for attribute generation), the prompt also asks: "Given the top-5 similar existing notes, which of these should be linked to the new note? Only link notes that share a meaningful relationship (dependency, causation, contradiction, refinement)."

This is not an additional LLM call — it piggybacks on the note creation call.

### 2.5 Memory evolution

A-MEM's insight: when new notes are linked to existing ones, the existing notes can be updated. If a new event reveals that the auth timeout was changed from 30s to 60s, and this event links to the existing auth timeout fact, the fact's `context` field is updated to reflect the change, and a new version entry is appended.

```python
def evolve_linked_notes(new_note: Note, linked_notes: list[Note]):
    for linked in linked_notes:
        # If the new note contradicts or refines a linked note
        if new_note.kind == "event" and linked.kind == "fact":
            # Check if the event contains updated information
            if is_update(new_note, linked):  # Semantic similarity on content
                linked.versions.append(VersionEntry(
                    value=extract_update(new_note),
                    confidence=new_note.confidence,
                    timestamp=new_note.created_at,
                    valid_until=None,
                    source=new_note.id,
                ))
                # Invalidate previous version
                linked.versions[-2]["valid_until"] = new_note.created_at
```

---

## 3. The agentic retrieval loop

### 3.1 Dual-process routing (System 1 / System 2)

Not every query needs the full reasoning loop. The Memory Agent first classifies the query:

**System 1 (fast path — 0 LLM calls):**
Fires when the query maps to a known entity, a direct lookup, or a simple factual question.

Detection heuristics:
- Query contains a known entity key or close fuzzy match
- Query is short (<8 words) and specific
- Query matches a known pattern ("what's the test command?", "which file handles auth?")

System 1 does: direct lookup → entity-linked notes → fuzzy fallback → return. Pure computation. ~15ms.

**System 2 (full agentic loop — 1 LLM call):**
Fires when the query is complex, ambiguous, multi-faceted, or when System 1's results are insufficient.

Detection:
- Query contains multiple concepts ("how does auth relate to the user model?")
- Query has temporal dimension ("what changed in the auth module this week?")
- Query is broad/strategic ("what's our testing philosophy?")
- System 1 returned fewer than 2 results above threshold

System 2 does: the full reasoning loop described below.

### 3.2 The System 2 retrieval loop

The Memory Agent is a tool-using LLM agent. It receives the query and a set of memory tools. It reasons about what it needs, calls tools iteratively, and produces the final context payload.

```
┌─────────────────────────────────────────────────────────────┐
│                    Memory Agent (1 LLM call)                │
│                                                             │
│  1. ANALYZE                                                 │
│     "What specific information do I need to answer this?"   │
│     → Decomposes into sub-questions                         │
│     → Initializes evidence gap tracker                      │
│                                                             │
│  2. SEARCH (hop 1)                                          │
│     → Calls search tools for each sub-question              │
│     → semantic_search(), fuzzy_search(), direct_lookup()    │
│                                                             │
│  3. EVALUATE + GAP DETECT                                   │
│     "What did I find? What's still missing?"                │
│     → Updates evidence gap tracker                          │
│     → Identifies entities mentioned in results that         │
│       should be followed                                    │
│                                                             │
│  4. HOP (multi-hop traversal)                               │
│     → traverse_links(entity, depth=2)                       │
│     → search_by_entity(discovered_entity)                   │
│     → temporal_search(if time signals detected)             │
│                                                             │
│  5. EVALUATE AGAIN                                          │
│     "Is the evidence gap closed?"                           │
│     → If yes → proceed to 6                                 │
│     → If no and iterations < max → reformulate query → 2   │
│                                                             │
│  6. PRUNE + RANK                                            │
│     → Remove noise (precision pass)                         │
│     → Check for missing evidence (recall pass)              │
│     → Score and rank final results                          │
│     → Fit to token budget with tier priority                │
│                                                             │
│  Output: assembled context payload                          │
└─────────────────────────────────────────────────────────────┘
```

### 3.3 Memory Agent tools

The agent has access to these tools. All are pure computation except where noted:

```python
# === Search tools (0 LLM calls each) ===

def semantic_search(query: str, kinds: list[str] = None, top_k: int = 10) -> list[ScoredNote]:
    """Embed query, cosine similarity against note embeddings. Optional kind filter."""

def fuzzy_search(query: str, top_k: int = 10) -> list[ScoredNote]:
    """rapidfuzz token_set_ratio against note content, keywords, and entity names."""

def direct_lookup(key: str) -> Note | None:
    """Exact match on note ID or entity name."""

def prefix_scan(prefix: str) -> list[Note]:
    """Find all notes whose entities start with prefix."""

# === Graph traversal tools (0 LLM calls each) ===

def traverse_links(note_id: str, depth: int = 2, kinds: list[str] = None) -> list[Note]:
    """BFS/DFS traversal from a note through its links. Optional kind filter.
    depth=1: immediate neighbors. depth=2: neighbors of neighbors."""

def find_related_entities(entity: str) -> list[Note]:
    """Find all notes that reference this entity in their entities list."""

def entity_graph(entity: str, depth: int = 2) -> dict:
    """Return the local subgraph around an entity: nodes + edges.
    Useful for understanding how concepts connect."""

# === Temporal tools (0 LLM calls each) ===

def temporal_search(query: str, time_range: tuple = None) -> list[Note]:
    """Find notes with temporal signals. Scan version histories for changes.
    If time_range specified, filter by created_at/updated_at within range."""

def version_history(entity: str) -> list[VersionEntry]:
    """Return full version history for a fact, showing what changed and when."""

def recent_changes(days: int = 7) -> list[Note]:
    """All notes created or updated in the last N days."""

# === Event tools (0 LLM calls each) ===

def recent_events(n_turns: int = 3) -> list[Note]:
    """Last N turns of events from current session. Always included in T0."""

def search_events(query: str, session_id: str = None) -> list[Note]:
    """Semantic search over event notes, optionally scoped to a session."""

def corrections() -> list[Note]:
    """All unresolved corrections from current session. Always included in T0."""

# === Preference tools (0 LLM calls each) ===

def match_preferences(action_types: list[str]) -> list[Note]:
    """Find preferences that apply to the given action types.
    action_types: 'code_writing', 'debugging', 'testing', 'git', etc."""

# === Belief tools (0 LLM calls each) ===

def search_beliefs(query: str) -> list[Note]:
    """Semantic search scoped to belief notes only."""
```

### 3.4 The Memory Agent prompt

```yaml
# memory-agent.j2
You are the Memory Agent. Your job is to assemble the best possible context
for the main agent by reasoning about what information is needed and retrieving
it through multiple hops.

User query: {{ query }}
Working state: {{ working_state }}

You have access to memory tools. Use them iteratively:

STEP 1 — ANALYZE
Decompose the query into specific information needs. What facts, events,
preferences, or procedures would help the main agent answer this well?
List 2-5 sub-questions.

STEP 2 — SEARCH
For each sub-question, call the appropriate tool:
- Use semantic_search for conceptual questions
- Use fuzzy_search when looking for specific names/identifiers
- Use direct_lookup when you know the exact entity
- Use match_preferences when the agent will be writing code or making choices

STEP 3 — EVALUATE
Look at what you found. For each sub-question, mark it as:
- SATISFIED: Found relevant, high-confidence information
- PARTIAL: Found something but it's incomplete or low-confidence
- MISSING: Found nothing relevant

STEP 4 — HOP
For any PARTIAL or MISSING sub-questions:
- Check if retrieved notes have links to follow: traverse_links(note_id, depth=2)
- Check if retrieved notes mention entities you haven't searched: find_related_entities(entity)
- If temporal question: version_history(entity) or recent_changes()
- Reformulate the sub-question and search again if needed

STEP 5 — PRUNE AND RANK
You now have a broad set of results. For each note, assess:
- Is it directly relevant to the query? (keep/drop)
- Is it fresh enough to trust? (trust/verify_warning)
- Does it duplicate another result? (keep best, drop rest)

Return ONLY the relevant notes, ranked by importance. Mark any that need
verification with a warning.

Max iterations: {{ max_hops }} (default 3)
Token budget for final payload: {{ token_budget }}

Respond with your reasoning trace and the final list of note IDs to include.
```

### 3.5 Why this is still only 1 LLM call

The Memory Agent executes as a single `agent.run()` call with tool use. The LLM produces a reasoning trace interleaved with tool calls:

```
Think: The user asks about auth timeout. I need:
  1. Current auth implementation details
  2. Timeout configuration
  3. Any recent changes to auth
  4. Testing procedures for auth

Action: semantic_search("auth implementation timeout")
Result: [note_001: "Auth uses JWT...", note_003: "Auth timeout reads from config"]

Action: traverse_links("note_001", depth=2)
Result: [note_002: "PyJWT >=2.8", note_007: "After touching auth, run test_auth.py"]

Action: traverse_links("note_003", depth=1)
Result: [note_004: "User fixed auth timeout - was 30s hardcoded, now reads from config"]

Think: Sub-questions 1, 2, 3 are SATISFIED. For sub-question 4 (testing),
I found note_007 which mentions test_auth.py. Let me check for recent events.

Action: search_events("auth test")
Result: [note_042: "Turn 5: ran make test-integration, all 24 tests pass"]

Think: All sub-questions satisfied. Pruning duplicates and ranking...

Final: [note_001, note_003, note_004, note_007, note_042]
  - note_004 gets verify_warning (updated 3 weeks ago)
```

This is one LLM call with 4 tool invocations. Each tool invocation is ~2-8ms of computation. Total latency: LLM reasoning time + ~25ms of tool execution. The multi-hop happened in the tool calls, not in additional LLM calls.

---

## 4. The evidence gap tracker

### 4.1 What it is

Borrowed from MemR³. The gap tracker is a structured representation of what the Memory Agent knows and doesn't know, updated after each search step.

```python
GapState = {
    "sub_questions": [
        {"question": "What auth mechanism does the project use?", "status": "satisfied", "evidence": ["note_001"]},
        {"question": "What is the timeout configuration?", "status": "satisfied", "evidence": ["note_003", "note_004"]},
        {"question": "Were there recent auth changes?", "status": "satisfied", "evidence": ["note_004"]},
        {"question": "What tests cover auth?", "status": "partial", "evidence": ["note_007"], "gap": "Don't know if tests passed recently"},
    ],
    "iteration": 2,
    "max_iterations": 3,
}
```

### 4.2 Gap-driven search refinement

When a sub-question is PARTIAL or MISSING, the agent doesn't just retry the same search. It reformulates based on what it learned:

- **MISSING → broaden**: If "auth timeout config" found nothing, try "timeout" alone, or "config file"
- **PARTIAL → narrow + hop**: If semantic search found the auth module but not the timeout detail, traverse links from the auth note to find connected config notes
- **PARTIAL → temporal**: If the fact was found but seems stale, search for recent events that might update it

### 4.3 Termination conditions

The loop terminates when:
1. All sub-questions are SATISFIED
2. Max iterations reached (default 3, configurable)
3. Two consecutive iterations produce no new evidence (plateau detection)

---

## 5. Mandatory vs. conditional retrieval (tiers)

The agentic loop produces a broad set of results. These are assembled into the final payload using the tiered priority system:

### 5.1 T0 — Always inject (mandatory, pre-loop)

T0 fires BEFORE the agentic loop. It's pure computation and always included:

**Recent events (last 2-3 turns):**
Filtered from event notes by turn number. Formatted as a compact narrative.

**Active corrections:**
Any event note where `content` contains a correction signal. Highest priority — these override everything.

**Working state:**
Current task, active files, pending todos from the Orchestrator.

T0 budget: ~400-800 tokens (scales with context window).

T0 does NOT go through the agentic loop. It's injected directly. This ensures the agent always has immediate conversational context regardless of what the retrieval loop produces.

### 5.2 T1 — Produced by the agentic loop (conditional on query)

Everything the Memory Agent finds through its reasoning loop. This is the meat:
- Facts relevant to the query's entities
- Related notes discovered through multi-hop traversal
- Procedures that apply to the detected task type
- Events from previous sessions that relate to the current query
- Version histories if temporal reasoning is needed

T1 budget: ~300-500 tokens. The agent prunes to fit.

### 5.3 T2 — Nice-to-have (fills remaining budget)

After T0 + T1, if token budget remains:
- **Preferences** matched by action type (code_writing, debugging, etc.)
- **Beliefs** relevant to the broad topic
- **Low-confidence notes** that might be useful but aren't certain

The Memory Agent decides what T2 content to include in its final step. It already has the gap state — it knows what it found and what might help further.

T2 budget: whatever remains, typically 100-300 tokens.

### 5.4 The assembled payload

```yaml
# T0: ALWAYS (mandatory, pre-loop)
recent_events:
  - "Turn 5: User asked to fix auth timeout. Agent read auth.py, found 30s hardcoded.
     Updated to read from config. Tests passed."
  - "Turn 6: User asked to update refresh token timeout too."

corrections:
  - "Config file is config/auth.yaml, not config.py" (turn 6)

working_state:
  task: "Update refresh token timeout"
  files: [src/token_service.py, config/auth.yaml]

# T1: FROM AGENTIC LOOP (multi-hop results)
retrieved:
  - id: note_001
    kind: fact
    content: "Auth uses JWT via PyJWT middleware pattern"
    confidence: 0.92
    linked_to: [note_002, note_003, note_007]

  - id: note_003
    kind: fact
    content: "Auth timeout reads from config/auth.yaml, default 60s"
    confidence: 0.87
    ⚠ UPDATED 3 WEEKS AGO — verify current value

  - id: note_007
    kind: procedure
    content: "After touching auth, always run test_auth.py first, then make test-integration"
    success_rate: 0.82

  - id: note_042
    kind: event
    content: "Last session: ran make test-integration, all 24 tests pass"

# T2: NICE TO HAVE (if budget allows)
preferences:
  - "User prefers reading config from YAML files, not env vars" (strength: 0.7)

beliefs:
  - "This project treats unit tests as fast-feedback gates, integration tests as correctness proofs"
```

---

## 6. The single-file store

### 6.1 File format

```python
# memory.py — auto-generated by remember SDK
# Last updated: 2026-03-24T14:32:01Z
# Notes: 1247 | Links: 3891 | Avg links/note: 3.1

NOTES = {
    "note_20260210_001": {
        "kind": "fact",
        "content": "Auth uses JWT via PyJWT middleware pattern",
        "context": "The authentication system is built as a FastAPI middleware that validates JWT tokens on every request. Uses PyJWT library for token decoding.",
        "keywords": ["auth", "jwt", "pyjwt", "middleware", "fastapi"],
        "tags": ["codebase", "auth", "security"],
        "entities": ["codebase.auth", "codebase.auth.middleware", "dependency.pyjwt"],
        "links": ["note_20260210_002", "note_20260210_003", "note_20260324_007"],
        "versions": [
            {"value": "Auth uses JWT via PyJWT, token validated in route handlers", "confidence": 0.8, "timestamp": "2026-01-15T10:00:00Z", "valid_until": "2026-02-10T09:00:00Z", "source": "note_evt_20260115_003"},
            {"value": "Auth uses JWT via PyJWT middleware pattern", "confidence": 0.92, "timestamp": "2026-02-10T09:00:00Z", "valid_until": None, "source": "note_evt_20260210_012"},
        ],
        "confidence": 0.92,
        "source_events": ["note_evt_20260210_012"],
        "created_at": "2026-01-15T10:00:00Z",
        "updated_at": "2026-02-10T09:00:00Z",
        "last_accessed": "2026-03-24T14:30:00Z",
        "access_count": 47,
    },

    "note_evt_20260324_001": {
        "kind": "event",
        "content": "User asked to fix auth timeout bug",
        "context": "User reported that auth requests are timing out in production",
        "keywords": ["auth", "timeout", "bug", "fix"],
        "tags": ["event", "user_request", "debugging"],
        "entities": ["codebase.auth", "codebase.auth.timeout"],
        "links": ["note_20260210_001"],
        "confidence": 1.0,
        "source_events": [],
        "created_at": "2026-03-24T14:30:00Z",
        "updated_at": "2026-03-24T14:30:00Z",
        "last_accessed": "2026-03-24T14:30:00Z",
        "access_count": 1,
        # Event-specific metadata
        "metadata": {"actor": "user", "action": "asked", "turn": 3, "sequence": 0, "session_id": "sess_20260324"},
    },

    "note_20260305_pref_001": {
        "kind": "preference",
        "content": "User prefers functional patterns over classes",
        "context": "Corrected agent twice when it suggested class-based approaches. User explicitly said 'I prefer functions over classes for this codebase'.",
        "keywords": ["functional", "classes", "code_style", "preference"],
        "tags": ["preference", "code_style"],
        "entities": ["user.code_style"],
        "links": ["note_evt_20260210_005", "note_evt_20260215_003"],
        "confidence": 0.85,
        "strength": 0.85,
        "action_types": ["code_writing", "refactoring"],
        "source_events": ["note_evt_20260210_005", "note_evt_20260215_003"],
        "created_at": "2026-02-10T11:00:00Z",
        "updated_at": "2026-02-15T14:00:00Z",
        "last_accessed": "2026-03-20T09:00:00Z",
        "access_count": 8,
    },

    # ... hundreds more
}

# Embeddings keyed to note IDs
EMBEDDINGS = {
    "note_20260210_001": [0.023, -0.041, 0.087, ...],   # 384-dim
    "note_evt_20260324_001": [-0.018, 0.044, 0.091, ...],
    # ...
}

# Metadata
META = {
    "last_reflection": "2026-03-24T02:00:00Z",
    "total_notes": 1247,
    "total_links": 3891,
    "schema_version": 3,
}
```

### 6.2 Why unified notes work better than separate stores

1. **Links cross kind boundaries.** A fact links to the event that created it, which links to the procedure learned from it, which links to the belief synthesized from multiple procedures. Separate stores require cross-store foreign keys; unified notes just use IDs.

2. **Search is universal.** `semantic_search("auth")` searches across ALL kinds simultaneously. The agent gets facts, events, procedures, and beliefs in one call, ranked by relevance. No need to search each store separately.

3. **Multi-hop traversal is seamless.** `traverse_links(note_id, depth=2)` follows links regardless of kind. A hop from a fact to an event to a procedure is just two dictionary lookups.

4. **Filtering by kind is trivial.** `search(query, kinds=["fact", "procedure"])` is a list filter on results, not a separate search.

---

## 7. Write path

### 7.1 Event recording (during execution, 0 LLM calls)

Events are recorded as notes with `kind: "event"` throughout the turn:

```python
mem.record_event(
    actor="tool", action="read", content="src/auth.py — 87 lines, JWT middleware",
    entities=["codebase.auth.middleware"],
    metadata={"file": "src/auth.py", "lines": 87, "turn": 3, "sequence": 2},
)
```

Events get entity-overlap links automatically (no LLM needed). If the event references `codebase.auth.middleware`, it's instantly linked to every other note that references that entity.

### 7.2 Inline corrections (0 LLM calls)

When a correction is detected, immediate writes happen:

```python
def handle_correction(user_input: str, context: WorkingState):
    # 1. Record the correction event
    correction_note = record_event(
        actor="user", action="corrected", content=user_input,
        entities=extract_entities(user_input),
    )

    # 2. Find the fact being corrected (fuzzy match on content)
    target = fuzzy_find_fact(user_input)
    if target:
        # 3. Supersede with new version
        target.versions.append(VersionEntry(
            value=extract_corrected_value(user_input),
            confidence=0.95,
            timestamp=now(),
            valid_until=None,
            source=correction_note.id,
        ))
        target.versions[-2]["valid_until"] = now()

        # 4. Link correction event to the updated fact
        add_link(correction_note.id, target.id)
```

### 7.3 End-of-turn extraction (1 LLM call, async)

After the response is shown to the user:

```yaml
# extract.j2
You are extracting memories from a completed interaction turn.

Turn events:
{% for event in turn_events %}
- [{{ event.metadata.actor }}] {{ event.metadata.action }}: {{ event.content }}
{% endfor %}

Existing notes with similar entities (for dedup):
{% for note in similar_existing %}
- {{ note.id }} ({{ note.kind }}): {{ note.content }}
{% endfor %}

For each new piece of information worth remembering, produce a note:
- kind: fact | preference | procedure
- content: One atomic piece of information (one sentence)
- context: A richer contextual description (2-3 sentences)
- keywords: 3-5 key concepts
- tags: Categorical tags
- entities: Entity references (use dot-separated namespaces: codebase.auth.middleware)
- confidence: 0.0-1.0
- link_to: IDs of existing notes this should link to (from the similar list above)

Special rules:
- Extract preferences when user corrects style, expresses opinions, or shows consistent behavior.
  Include action_types (code_writing, debugging, testing, git, etc.)
- Extract procedures when a pattern succeeded or failed repeatedly.
  Include applies_when condition.
- If new info updates an existing note, set action: "supersede" and reference the existing note ID.
- If new info is redundant with an existing note, set action: "skip".

Respond in YAML.
```

### 7.4 Conflict resolution

For each extracted note, before writing:

```python
async def write_with_conflict_check(candidate: Note):
    # 1. Entity overlap check (free)
    entity_matches = find_by_entities(candidate.entities, kinds=[candidate.kind])

    # 2. Semantic similarity check (free)
    semantic_matches = semantic_search(candidate.content, kinds=[candidate.kind], top_k=3)

    # 3. Merge both match sets
    all_matches = dedupe(entity_matches + semantic_matches)

    if not all_matches or all_matches[0].score < 0.7:
        # No conflict — create note, compute embedding, generate links
        create_note(candidate)
        return

    best_match = all_matches[0]

    if best_match.score > 0.9 and candidate.kind == best_match.kind:
        # Very similar existing note — this is an update, not a new note
        supersede(best_match.id, candidate)
        return

    # Ambiguous — was already handled by the extraction LLM which saw
    # the similar_existing list and made a link_to / supersede / skip decision
    apply_extraction_decision(candidate)
```

The key optimization: the extraction prompt already receives the similar existing notes and makes the conflict decision. The write path just executes the decision. No additional LLM call for arbitration.

---

## 8. Reflection loop (cron)

### 8.1 Triggers

- **On session end** (default for CLI tools)
- **Every N hours** (configurable, for long-running agents)
- **Manual** (`mem.reflect()`)

### 8.2 Operations

**Operation 1 — Link density check (0 LLM calls)**
Scan for orphan notes (0 links). Attempt entity-overlap and semantic-similarity linking for any orphans found. This catches notes that were created during fast inline writes and didn't get fully linked.

**Operation 2 — Staleness scan (0 LLM calls)**
Mark notes with `staleness_risk` based on `last_accessed` and `updated_at` relative to current date.

**Operation 3 — Preference reinforcement (0 LLM calls)**
Scan recent correction events. If multiple corrections point to the same preference, increase its `strength`. If a new pattern emerges (3+ corrections on the same topic with no existing preference), flag it as a candidate for belief synthesis.

**Operation 4 — Belief synthesis (1-3 LLM calls)**

```yaml
# reflect.j2
Review accumulated memories to synthesize higher-order insights.

Recent event summaries (last {{ window_days }} days):
{% for note in recent_events %}
- {{ note.created_at }}: {{ note.content }} ({{ note.metadata.action }})
{% endfor %}

High-confidence facts:
{% for note in high_confidence_facts %}
- {{ note.id }}: {{ note.content }} (links: {{ note.links | length }})
{% endfor %}

Current beliefs:
{% for note in beliefs %}
- {{ note.id }}: {{ note.content }} (confidence: {{ note.confidence }})
{% endfor %}

Preference candidates from implicit patterns:
{% for candidate in preference_candidates %}
- {{ candidate.topic }}: {{ candidate.evidence_count }} supporting events
{% endfor %}

Tasks:
1. SYNTHESIZE new beliefs from patterns across 3+ notes.
   A belief should capture something NO single note says — an insight
   that emerges from the connection between notes.
2. UPDATE existing beliefs — adjust confidence, refine content.
3. INVALIDATE beliefs that conflict with recent evidence.
4. CONFIRM or REJECT preference candidates.
5. PROMOTE recurring event patterns to procedures (need 3+ successes).
6. IDENTIFY highly-linked entities that lack a summary note — create one.

For each action, provide the note structure (kind, content, context,
keywords, entities, links, confidence).

Respond in YAML.
```

**Operation 5 — Embedding maintenance (0 LLM calls)**
Recompute embeddings for modified notes. Remove embeddings for deleted notes. ~50ms typical.

**Operation 6 — Event compaction (0 LLM calls)**
Cold session events (older than `compaction_retention_days`) get their metadata stripped, keeping only summary events. Original events remain in the file but are excluded from embedding index.

---

## 9. LLM call budget

### 9.1 Per-turn costs

| Operation | LLM calls | Condition |
|-----------|-----------|-----------|
| System 1 retrieval | 0 | Simple/direct queries |
| System 2 retrieval | 1 | Complex/multi-hop queries |
| Event recording | 0 | Every turn |
| Inline corrections | 0 | When user corrects |
| End-of-turn extraction | 1 | After response (async) |
| **Typical turn total** | **1-2** | |

### 9.2 Per-session costs

| Operation | LLM calls | When |
|-----------|-----------|------|
| Session-end event compression | 1 | On close |
| **Session overhead** | **1** | |

### 9.3 Per-reflection costs

| Operation | LLM calls | When |
|-----------|-----------|------|
| Link density check | 0 | Every cycle |
| Staleness scan | 0 | Every cycle |
| Preference reinforcement | 0 | Every cycle |
| Belief synthesis | 1-3 | Every cycle |
| Embedding maintenance | 0 | Every cycle |
| Event compaction | 0 | Every cycle |
| **Reflection total** | **1-3** | |

### 9.4 Comparison (20 turns/session, 2 sessions/day)

| System | LLM calls/day | Multi-hop capable? |
|--------|--------------|-------------------|
| Mem0 | ~80-120 | Limited (graph variant only) |
| Supermemory ASMR | ~200+ | Yes (parallel reader agents) |
| Hindsight | ~60-80 | Yes (TEMPR + CARA) |
| A-MEM | ~40-60 | Yes (link traversal) |
| MemR³ | ~60-100 | Yes (retrieve-reflect loop) |
| **remember v3** | **~42-48** | **Yes (agentic loop + link traversal)** |

The efficiency comes from: System 1 handling ~60% of queries at 0 LLM calls, tool calls in System 2 being pure computation, and extraction piggybacking link decisions onto the note creation call.

---

## 10. SDK interface

```python
from remember import Memory

mem = Memory(
    path="./memory.py",
    embedding_model="all-MiniLM-L6-v2",
    llm=my_llm_callable,          # Any callable: (system_prompt, user_prompt, tools) → str
    context_window=4096,
    memory_budget_ratio=0.25,
    max_hops=3,                   # Max iterations in System 2 loop
    link_similarity_threshold=0.75,
    retrieval_similarity_threshold=0.4,
    reflection_schedule="on_session_end",
)


# === TURN LIFECYCLE ===

# Start of turn: agentic retrieval
context = await mem.turn_start(
    query="fix the auth timeout bug",
    working_state=WorkingState(files=["auth.py"], task="debugging"),
)
# context.t0: str      — recent events, corrections, working state (always present)
# context.t1: str      — agentic loop results (multi-hop, gap-driven)
# context.t2: str      — preferences, beliefs (if budget allows)
# context.full: str    — all tiers, YAML-formatted, budget-fitted
# context.gap_state: GapState  — what was found vs still missing
# context.notes_used: list[str] — note IDs included (for traceability)
# context.system_used: int      — 1 (System 1) or 2 (System 2)
# context.hops: int             — how many search iterations were needed
# context.token_count: int

# During turn: record events
mem.record_event(
    actor="tool", action="read", content="src/auth.py — 87 lines",
    entities=["codebase.auth.middleware"],
    metadata={"file": "src/auth.py"},
)

# End of turn: extract + link + persist
await mem.turn_end(outcome="success", files_touched=["src/auth.py"])


# === SESSION LIFECYCLE ===

mem.session_start()
await mem.session_end()    # Compress events, final extraction, persist


# === REFLECTION ===

report = await mem.reflect()
# report.beliefs_created: list[Note]
# report.beliefs_updated: list[Note]
# report.procedures_promoted: list[Note]
# report.preferences_confirmed: list[Note]
# report.stale_notes_flagged: list[str]
# report.orphans_linked: int


# === DIRECT ACCESS (for agent tools) ===

mem.get(note_id)                                        # Direct lookup
mem.search(query, kinds=["fact"], top_k=10)             # Semantic search
mem.traverse(note_id, depth=2, kinds=["fact", "event"]) # Graph traversal
mem.entity_graph("codebase.auth", depth=2)              # Local subgraph
mem.history("note_20260210_001")                        # Version history
mem.recent_events(n_turns=3)                            # Event access


# === WRITE (for agent tools) ===

mem.record_event(actor, action, content, entities, metadata)
mem.put_note(kind, content, entities, confidence, ...)
mem.supersede(note_id, new_content, confidence, source)
mem.add_link(note_id_a, note_id_b)
mem.flag_stale(note_id, reason)


# === INTROSPECTION ===

mem.stats()                   # Note counts by kind, link density, file size
mem.graph_stats()             # Avg links/note, largest clusters, orphan count
mem.token_report()            # Token usage per tier last turn
mem.cost_report()             # LLM calls this session
mem.gap_report()              # Last gap state — what was found vs missing
```

---

## 11. Framework integrations

### 11.1 MCP server

```python
from remember import Memory, MCPServer

mem = Memory("./memory.py", llm=my_llm)
server = MCPServer(mem, tools=[
    "recall",              # Full agentic retrieval (turn_start)
    "search",              # Direct semantic search
    "traverse",            # Graph traversal
    "store_fact",          # Write a fact note
    "store_event",         # Record an event
    "reflect",             # Trigger reflection
    "version_history",     # Temporal queries
])
server.run()
```

### 11.2 PydanticAI tools

```python
from remember import Memory

mem = Memory("./memory.py", llm=my_llm)

@agent.tool
async def recall_memory(ctx, query: str) -> str:
    context = await mem.turn_start(query=query, working_state=ctx.working_state)
    return context.full

@agent.tool
async def search_memory(ctx, query: str, kinds: list[str] = None) -> str:
    results = mem.search(query, kinds=kinds)
    return mem.format_results(results, format="yaml")

@agent.tool
async def traverse_memory(ctx, note_id: str, depth: int = 2) -> str:
    results = mem.traverse(note_id, depth=depth)
    return mem.format_results(results, format="yaml")

@agent.tool
async def store_memory(ctx, content: str, kind: str = "fact",
                       entities: list[str] = None) -> str:
    note = mem.put_note(kind=kind, content=content, entities=entities or [])
    return f"Stored: {note.id} (linked to {len(note.links)} existing notes)"
```

---

## 12. Benchmark strategy

### 12.1 Why the agentic loop wins multi-hop

LongMemEval's multi-session and LoCoMo's multi-hop categories require connecting information scattered across conversations. Single-pass retrieval finds one piece. The agentic loop finds the first piece, follows its links to find the second, evaluates the gap, searches for the third.

Example LoCoMo multi-hop question: "What restaurant did the user recommend to the friend who works at the hospital?"

Single-pass search: query "restaurant recommendation hospital" → might find the restaurant mention OR the hospital mention, rarely both.

Agentic loop:
1. Search "restaurant recommendation" → finds note about restaurant suggestion
2. That note links to the conversation about the friend → traverse link
3. Friend note links to their occupation → traverse link → finds hospital reference
4. Gap closed. Return the connected chain.

### 12.2 Why temporal versioning wins knowledge-update

Knowledge-update questions present contradictory facts across sessions. The latest fact is correct.

Systems that destructively update: lose the old value. Can't answer "what was the previous X?"
Systems that store raw conversations: retrieve both old and new via vector search, can't tell which is current.

`remember`: the `versions` list on the note explicitly marks validity periods. The temporal search tool finds version boundaries. The agent can answer both "what is X?" and "what was X before it changed?"

### 12.3 Why beliefs win preference inference

Preference questions require inferring implicit patterns. "Does the user prefer X?" The user never said "I prefer X" — it's inferred from 5 corrections across 3 sessions.

The reflection loop synthesizes these patterns into preference notes with explicit `strength` scores and `source_events` traceability. The agentic loop retrieves them directly rather than trying to infer the preference from scattered events at query time.

---

## 13. File structure

```
remember/
├── __init__.py            # Exports Memory class
├── memory.py              # Memory class — main entry point, turn/session lifecycle
├── store.py               # NoteStore — unified note dict, CRUD, atomic file I/O
├── types.py               # Note, VersionEntry, GapState, ScoredNote, etc.
├── agent.py               # MemoryAgent — the agentic retrieval loop (System 1 + 2)
├── tools.py               # Tool implementations: search, traverse, temporal, etc.
├── routing.py             # System 1/2 classifier, intent detection heuristics
├── linker.py              # Dynamic link generation (entity overlap, semantic, LLM)
├── evolution.py           # Note evolution when links update existing notes
├── retrieval.py           # Semantic search, fuzzy search, scoring, merging
├── embeddings.py          # Local embeddings (sentence-transformers) + cache
├── extraction.py          # Write path: end-of-turn extraction, conflict resolution
├── reflection.py          # Cron: belief synthesis, staleness, compaction
├── temporal.py            # Version history, temporal search, change detection
├── serializer.py          # Read/write the single Python file atomically
├── formatter.py           # Format results as YAML/markdown for injection
├── integrations/
│   ├── mcp.py             # MCP server
│   ├── pydantic_ai.py     # PydanticAI tool wrappers
│   └── langchain.py       # LangChain tool wrappers
├── templates/
│   ├── memory-agent.j2    # System 2 agentic retrieval prompt
│   ├── extract.j2         # Write path extraction
│   └── reflect.j2         # Cron reflection
└── cli.py                 # CLI: stats, search, reflect, export
```

~2500 lines of Python. Two dependencies: `sentence-transformers`, `rapidfuzz`.

---

## 14. Implementation phases

### Phase 1 — Note store + persistence (2 days)
Build `store.py`, `types.py`, `serializer.py`. CRUD on unified note structure. Atomic Python file I/O. Entity-overlap linking (no LLM). Test: create notes, verify links form automatically from shared entities.

### Phase 2 — Embeddings + basic retrieval (1-2 days)
Add `embeddings.py`, `retrieval.py`. Semantic search + fuzzy search + direct lookup. Semantic-similarity linking. Test: search finds relevant notes across kinds.

### Phase 3 — System 1 fast path (1 day)
Build `routing.py`. Implement System 1 classification heuristics. Wire direct lookup + entity traversal for simple queries. Test: "what's the test command?" resolves in <20ms with 0 LLM calls.

### Phase 4 — System 2 agentic loop (2-3 days)
Build `agent.py`, `tools.py`. Implement the Memory Agent as a tool-using LLM agent with the evidence gap tracker. Multi-hop traversal via link following. Test: complex queries produce multi-hop results that single-pass retrieval misses.

### Phase 5 — Write path (2 days)
Build `extraction.py`, `linker.py`, `evolution.py`. Event recording, end-of-turn extraction with link generation, conflict resolution, note evolution. Test: memories accumulate correctly, links grow organically, facts update via supersede.

### Phase 6 — Reflection loop (2 days)
Build `reflection.py`. Belief synthesis, preference reinforcement, staleness scanning, compaction. Test: beliefs emerge from patterns, procedures get promoted from events.

### Phase 7 — Temporal (1 day)
Build `temporal.py`. Version history queries, temporal search, change detection. Test: knowledge-update and temporal-reasoning queries return correct versioned results.

### Phase 8 — Benchmark + tune (3-5 days)
Ingest LongMemEval + LoCoMo. Run benchmarks. Measure per-category accuracy. Tune: retrieval weights, link thresholds, System 1/2 routing, extraction prompts, reflection prompts. This is where most time goes.

### Phase 9 — Integrations + packaging (1-2 days)
MCP server, PydanticAI tools, LangChain tools, CLI. Package for pip.

**Total: ~16-21 days to benchmark-validated SDK.**

---

## 15. Open questions

1. **System 1/2 routing accuracy.** If the heuristic misclassifies a complex query as simple, System 1 returns shallow results and the main agent gets bad context. Mitigation: if the main agent's response quality is poor (detected by user correction or explicit feedback), retroactively re-run with System 2 and update routing heuristics.

2. **Link explosion.** In a large memory store (1000+ notes), entity-overlap linking could create too many links, making traversal noisy. Mitigation: cap links per note (default 15), prioritize by semantic similarity, prune weakest links during reflection.

3. **Python file size ceiling.** At ~5000 notes with embeddings, the file could reach 30-40MB. Import time stays under 500ms but the file becomes unwieldy for human editing. Mitigation: offer a split-file mode where EMBEDDINGS lives in a separate `.npy` file and NOTES stays as the human-readable Python file.

4. **Reflection quality depends on model.** SLMs may produce shallow beliefs. Mitigation: allow a separate, larger model for reflection (it runs in background, cost is 1-3 calls per session, can afford a smarter model). Or use the same model but with a more structured prompt that constrains the synthesis to specific patterns.

5. **Cold start.** First session has zero notes and zero links. The agentic loop has nothing to traverse. Mitigation: the first few sessions rely heavily on System 1 (direct lookups and entity-overlap) while the note network builds organically. After ~5-10 sessions, the link graph is dense enough for meaningful multi-hop.

6. **Benchmark vs. production gap.** Benchmarks test memory with complete conversation histories ingested upfront. Production use builds memory incrementally turn by turn. The note-linking mechanism should produce similar graph structures either way, but ingestion order might affect link density. Test both paths.