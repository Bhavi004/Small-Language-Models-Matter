# Building Agent Tools with PydanticAI

This folder contains the tools that the orchestrator agent can call while solving user requests. In an agentic system, tools are not just helper functions. They are the agent's execution surface:

- they define what actions the model is allowed to take
- they shape how reliably the model can act
- they determine how safe, scalable, and observable the system will be

This guide explains:

- what is required to set up a tool-driven agent system
- how tools should be designed for scalable agentic workflows
- how this repository wires tools into the agent
- how to build new tools with PydanticAI

## 1. What a tool is in an agentic system

A tool is a typed capability exposed to the model. The model decides when to call it, but we decide:

- what the tool is named
- what inputs it accepts
- what outputs it returns
- what side effects it is allowed to perform
- what context and permissions it can access

That means tool design is product design, API design, and safety engineering at the same time.

Good tools are:

- narrow in scope
- explicit about side effects
- easy for the model to understand
- easy for humans to monitor
- reliable under retries
- safe to call repeatedly

Bad tools are:

- too broad
- ambiguous in purpose
- inconsistent in output shape
- able to perform many unrelated actions
- difficult to validate or recover from when they fail

## 2. What is required to set up a tool-driven agent

Before writing tools, make sure the surrounding system is in place.

### 2.1 A clear execution boundary

The agent should not have raw unrestricted access to the host system. It should act through controlled surfaces.

In this repo, that boundary is mainly provided through:

- `SandboxService` for filesystem and command execution
- curated tool registration in [tools.py](tools/tools.py)
- shared runtime dependencies passed through `AgentContext`

This is the first scalability rule: constrain the execution surface early.

### 2.2 Shared runtime dependencies

Every non-trivial tool needs access to shared services such as:

- sandbox or container execution
- database clients
- HTTP clients
- streaming/event emitters
- per-session memory
- cached prior tool results

In this codebase, these live in [context.py](context.py) inside `AgentContext`.

Important fields:

- `sandbox`
- `database`
- `tool_context`
- `session_context`
- `stream_callback`

This is the right pattern. Tools should depend on the shared context rather than re-creating expensive state on every call.

### 2.3 Tool-specific memory

Agents often need more than conversation history. They also need operational memory:

- previous searches
- uploaded files
- execution logs
- crawled pages
- saved artifacts

This repo keeps that state in [tool_context.py](tools/tool_context.py). That is useful because it keeps tool state separate from model message history.

Use tool context when:

- the agent may need to refer back to previous tool outputs
- the UI needs to show tool history
- retries should avoid duplicate work
- workflows span many tool calls

### 2.4 A registry for toolsets

As the number of tools grows, they should be grouped by domain rather than dumped into one file.

This repo already follows that pattern:

- [sandbox_tool.py](tools/sandbox_tool.py)
- [webtool.py](tools/webtool.py)
- [tools.py](tools/tools.py) for aggregation

`get_agent_tools()` combines them into one `CombinedToolset`, which is then passed to the `Agent`.

### 2.5 A model + orchestration layer

Tools do not run by themselves. They need an orchestrator that:

- creates the model
- injects dependencies
- passes toolsets to the agent
- controls message history
- decides execution strategy

That wiring happens in [main.py](main.py).

### 2.6 Observability

If tools are going to scale, they need to be observable. At minimum, track:

- tool name
- arguments
- start/end time
- duration
- success/failure
- retry count
- side effects performed

This repo already emits some events through `ctx.deps.emit(...)`. Keep leaning into that pattern.

### 2.7 Infrastructure behind the tools

Some tools depend on external services. In this repo, examples include:

- a local search service at `http://127.0.0.1:7000`
- Ollama at `http://localhost:11434`
- the sandbox/container runtime
- optional database access

When you document or ship a tool, always document its backing dependencies too. A tool is only as reliable as the service behind it.

### 2.8 Minimal local setup for this repository

If you are setting this project up from scratch, the practical checklist is:

- Python environment with the project dependencies installed
- a reachable model backend configured through [constants.py](constants.py)
- Ollama running if you want the current crawler extraction flow to work
- the search service running on `127.0.0.1:7000` if you want web search
- the sandbox/container service available for filesystem and command tools
- optional Postgres on port `5433` if database workflows are enabled
- writable output directories for reports and saved artifacts

Without these surrounding services, the tool definitions may still load, but the agent will not be able to use them reliably.

## 3. PydanticAI concepts you need to know

PydanticAI gives you the core primitives for building typed tools.

### 3.1 `Agent`

The `Agent` owns:

- the model
- the dependency type
- the toolsets
- history processors
- output/retry strategy

In this repo, the main agent is created in [main.py](main.py).

### 3.2 `RunContext[AgentContext]`

`RunContext` gives a tool access to runtime dependencies and execution metadata.

In this project, tools use `RunContext[AgentContext]`, which means every tool can access:

- `ctx.deps.sandbox`
- `ctx.deps.database`
- `ctx.deps.tool_context`
- `ctx.deps.session_context`
- `ctx.deps.emit(...)`

This is the bridge between a typed tool definition and the actual runtime system.

### 3.3 `FunctionToolset`

`FunctionToolset` is how you expose Python callables as tools.

This repo uses that pattern heavily:

```python
return FunctionToolset(
    tools=[self.list_files, self.read_file, self.write_file, self.execute_command],
    strict=True,
)
```

`strict=True` is a good default because it forces the model to respect the declared schema more closely.

For small experiments, PydanticAI also supports attaching tools directly on an agent with decorators. For a growing multi-tool system like this repository, `FunctionToolset` plus `CombinedToolset` is usually the better long-term shape because registration stays centralized and tool families stay modular.

### 3.4 `CombinedToolset`

As the system grows, you usually want multiple tool families:

- local execution tools
- web/search tools
- database tools
- planning/task tools
- persistence/output tools

`CombinedToolset` lets you merge those tool families into one surface for the agent.

### 3.5 `Field(...)`

Pydantic `Field` descriptions matter a lot. They are not just validation metadata. They also help the model understand:

- when to use a tool
- what each argument means
- what good input looks like

This is one of the easiest high-leverage improvements you can make.

### 3.6 `ToolReturn`

This repo returns `ToolReturn` objects. That is useful when you want a consistent tool return wrapper.

For agentic systems, the output should be:

- readable by the model
- predictable in shape
- concise
- easy to log

If the response is large or structured, prefer returning structured JSON-like data or a summarized result plus a stored reference.

### 3.7 `ModelRetry`

`ModelRetry` is useful when the model gave bad tool input but the problem is recoverable. In [webtool.py](tools/webtool.py), it is used when the schema input is invalid.

That is better than letting the tool silently fail with an opaque error.

## 4. How tools are wired in this repo

The current flow is:

1. Tool classes define one or more methods.
2. Each class exposes a `return_tool_set()` method.
3. [tools.py](tools/tools.py) aggregates them with `CombinedToolset`.
4. [main.py](main.py) passes the combined toolset into the `Agent`.
5. Each tool reads and writes runtime state through `AgentContext`.

In short:

```text
Tool method -> FunctionToolset -> CombinedToolset -> Agent -> Model can call tool
```

That is a solid pattern because registration is centralized while implementation stays modular.

## 5. Design principles for scalable agent tools

If you want tools to scale in an agentic scenario, keep these rules in mind.

### 5.1 One tool, one job

Avoid "do everything" tools.

Better:

- `search_web(query, limit)`
- `read_file(path)`
- `write_file(path, content)`

Worse:

- `system_helper(action, payload)`

The model performs better when each tool has a clear affordance.

### 5.2 Make side effects explicit

The name should reveal whether the tool only reads or also mutates state.

Examples:

- read-only: `list_files`, `read_file`, `search`
- side-effecting: `write_file`, `execute_command`, `store_output`

This matters for safety, retries, and auditability.

### 5.3 Use tight input schemas

Good schemas reduce hallucinated arguments and make the tool easier to call correctly.

Prefer:

- typed arguments
- constrained numeric ranges where useful
- explicit descriptions
- domain-specific examples

Avoid:

- large unstructured blobs when a few fields would do
- overloaded `payload: dict`
- optional arguments that change the tool's meaning too much

### 5.4 Return predictable outputs

Agents compose better when tool outputs are stable.

Good output patterns:

- plain strings for simple human-readable summaries
- dictionaries or models for structured results
- IDs or references when content is too large

Avoid returning:

- mixed formats
- debug dumps
- giant raw payloads unless absolutely necessary

### 5.5 Favor determinism

The more deterministic a tool is, the more reliable the overall agent becomes.

Try to keep tool behavior stable under:

- retries
- reordered calls
- repeated calls with the same input

For external APIs, idempotency keys and caching can help.

### 5.6 Keep tools composable

Scalable agents usually solve tasks by chaining simple tools, not by calling one magical mega-tool.

Example chain:

1. search for candidate pages
2. crawl selected URLs
3. extract structured data
4. write a report

This is better than a single tool that does all four steps invisibly.

### 5.7 Separate planning from acting

Not every capability should be a tool. Some work belongs in the prompt or agent reasoning layer.

Use tools for:

- external IO
- state mutation
- privileged actions
- expensive computations
- fetching fresh information

Do not create tools for things the model can already do reliably in plain text.

### 5.8 Treat every tool as a production API

Each tool should have:

- validation
- timeouts
- clear errors
- logging
- test coverage
- permission boundaries
- documentation

If you would not expose it as an internal API, do not expose it to an autonomous model.

## 6. How to write a new tool with PydanticAI

Use this workflow.

### Step 1: define the capability boundary

Ask:

- what exact problem does this tool solve
- is it read-only or does it change state
- what service does it depend on
- what is the smallest useful interface
- what could go wrong if the model misuses it

If the tool does more than one core thing, split it.

### Step 2: define the input contract

Use explicit types and `Field` descriptions.

Bad:

```python
def call_api(payload: dict):
    ...
```

Better:

```python
from pydantic import Field
from pydantic_ai import RunContext, ToolReturn

async def search_docs(
    self,
    ctx: RunContext[AgentContext],
    query: str = Field(..., description="The documentation query to search for."),
    limit: int = Field(5, description="Maximum results to return.", ge=1, le=10),
) -> ToolReturn:
    ...
```

### Step 3: implement the tool logic

A good tool implementation usually does this:

1. emit a trace/log event
2. validate or normalize input
3. call the backing service
4. handle expected failures
5. store useful state in `tool_context` if needed
6. return a concise, predictable result

### Step 4: register it as a `FunctionToolset`

Example skeleton:

```python
import httpx
from pydantic import Field
from pydantic_ai import FunctionToolset, RunContext, ToolReturn

from context import AgentContext


class DocsTool:
    def __init__(self):
        self.client = httpx.Client(timeout=20.0)
        self.base_url = "https://example.internal/api"

    async def search_docs(
        self,
        ctx: RunContext[AgentContext],
        query: str = Field(..., description="What to search in the docs."),
        limit: int = Field(5, description="Maximum results to return.", ge=1, le=10),
    ) -> ToolReturn:
        await ctx.deps.emit("tool_call", {"tool": "search_docs", "args": {"query": query, "limit": limit}})

        try:
            response = self.client.get(
                f"{self.base_url}/search",
                params={"q": query, "limit": limit},
            )
            response.raise_for_status()
            results = response.json()

            summary = []
            for item in results:
                summary.append(f"- {item['title']}: {item['url']}")

            return ToolReturn(return_value="\n".join(summary) or "No results found.")
        except Exception as e:
            return ToolReturn(return_value=f"Search failed: {e}")

    def return_tool_set(self):
        return FunctionToolset(tools=[self.search_docs], strict=True)
```

### Step 5: add it to the combined registry

In [tools.py](tools/tools.py):

```python
list_of_tool_sets = [
    SandboxTool().return_tool_set(),
    WebTool().return_tool_set(),
    DocsTool().return_tool_set(),
    todo_toolset,
]
```

### Step 6: update context only if the tool needs memory

Do not put every temporary value into shared context.

Add new tool context only when:

- later turns need the data
- later tools depend on the result
- the UI or logs need a durable record
- deduplication/retry handling needs it

### Step 7: test behavior before exposing it broadly

At minimum test:

- valid input
- invalid input
- timeout/error path
- empty result path
- repeated calls
- any side-effect behavior

## 7. Patterns that matter in agentic systems

Traditional APIs are called by humans or deterministic code. Agent tools are called by probabilistic planners. That changes how you should design them.

### 7.1 Descriptions are part of the interface

For agent tools, descriptions are not "nice to have". They directly influence tool selection quality.

Every tool should explain:

- when to use it
- when not to use it
- the shape of acceptable input
- important constraints

The descriptions in [sandbox_tool.py](tools/sandbox_tool.py) are a good starting point.

### 7.2 Prefer async for IO-bound work

Network and crawler tools are natural candidates for async implementations.

General rule:

- CPU-bound local formatting can stay sync
- network calls, crawling, and long-running external calls should prefer async

If you wrap async work, do it intentionally and document why.

### 7.3 Keep outputs small enough for the model

Large tool outputs can hurt both cost and reasoning quality.

Prefer:

- summaries
- extracted fields
- top-k slices
- references to saved output

Instead of:

- entire webpages
- huge logs
- full file trees unless necessary

### 7.4 Design for retries

Agents will retry. Models will re-issue calls. Networks will fail.

Make sure tools can handle:

- duplicate inputs
- partially completed work
- transient failures
- malformed model arguments

### 7.5 Build in back-pressure

For scalable systems, tools need operational controls:

- timeouts
- rate limits
- request budgets
- max result counts
- file size caps
- concurrency limits

Without these, the agent can accidentally create load spikes or runaway loops.

### 7.6 Classify tools by risk

Not all tools should be treated equally.

Low-risk tools:

- search
- read-only retrieval
- listing metadata

Medium-risk tools:

- writing files
- creating records
- scheduling jobs

High-risk tools:

- shell execution
- deleting data
- changing production state
- spending money through external APIs

High-risk tools should have extra safeguards, narrower schemas, and often approval steps.

## 8. Practical considerations for scalable tools

These are the considerations most teams discover late. It is better to plan for them early.

### 8.1 Naming

Tool names should be action-oriented and unambiguous.

Good:

- `search_web`
- `read_file`
- `create_invoice`

Bad:

- `helper`
- `run`
- `manage_data`

### 8.2 Versioning

If a tool contract changes, the prompt, tests, and downstream expectations may all break.

For important tools:

- version the behavior
- migrate callers gradually
- avoid silent shape changes

### 8.3 Timeouts and retries

Every external dependency should have a timeout. Retries should be selective:

- retry transient HTTP/network failures
- do not blindly retry destructive writes
- return actionable errors when recovery is possible

### 8.4 Authentication and secrets

Never hardcode secrets in tool code. A tool should receive credentials through secure runtime configuration.

Document:

- which environment variables are required
- which services must be reachable
- what permissions the credentials grant

### 8.5 Observability and auditing

Log enough to answer:

- what tool was called
- with what arguments
- by which session
- what happened
- how long it took
- what changed

For sensitive tools, audit logs are essential.

### 8.6 Human approval

Some tool calls should not be fully autonomous.

Examples:

- deleting files
- running dangerous shell commands
- sending emails
- creating costly cloud resources

A scalable agent platform usually supports approval gates for high-impact actions.

### 8.7 Caching

Caching is often the easiest performance win for read-heavy tools:

- search results
- crawled pages
- schema lookups
- derived summaries

Cache where freshness requirements allow it.

### 8.8 Testing

You want tests at three levels:

- unit tests for tool logic
- integration tests for service calls
- agent-level tests that verify the model can use the tool correctly

Tool tests are especially important because a small schema change can break the planner.

### 8.9 When to move beyond in-process tools

As the system grows, not every tool needs to live in the same Python process.

Consider external tool servers or MCP when:

- multiple agents need the same tool surface
- tools need separate deployment and scaling
- credentials should be isolated from the core agent process
- different teams own different capabilities

In-process `FunctionToolset`s are a great default. External tool boundaries become useful when organizational or operational complexity starts growing.

## 9. Recommended structure for a new tool

Use a structure close to this:

```text
a2/tools/
  my_tool.py
  tool_context.py
  tools.py
  README.md
```

Inside the tool:

```python
class MyTool:
    def __init__(self, ...):
        ...

    async def useful_action(self, ctx: RunContext[AgentContext], ...):
        ...

    def return_tool_set(self):
        return FunctionToolset(tools=[self.useful_action], strict=True)
```

Keep initialization lightweight unless a client is intentionally reused.

## 10. A checklist before adding a tool

Before exposing a new tool to the agent, check:

- Is the tool focused on one clear capability?
- Are the input fields typed and well-described?
- Are dangerous side effects explicit?
- Is there a timeout on every external call?
- Is the output stable and compact?
- Are errors actionable?
- Do we need to store anything in `tool_context`?
- Do we need audit logs or UI events?
- Is the tool safe under retries?
- Is it registered in `get_agent_tools()`?
- Do tests cover success, failure, and retry scenarios?

If several answers are "no", the tool likely needs more design work before being exposed to the model.

## 11. Applying this guide to the current repo

The current repository already has a good starting shape:

- tool implementations are separated by domain
- tool registration is centralized
- runtime dependencies are shared through `AgentContext`
- tool memory is kept in `ToolContext`
- the orchestrator passes toolsets into the agent in one place

The next maturity steps for a system like this would usually be:

- standardize tool return shapes for machine-readability
- add stronger timeout/retry policies around external services
- expand tool-level tests
- add more structured observability around tool calls
- make high-risk tools more permission-aware
- keep tool descriptions extremely explicit as the tool surface grows

## 12. Further reading

Official PydanticAI docs that are useful when extending this system:

- Tools: `https://ai.pydantic.dev/tools/`
- Toolsets: `https://ai.pydantic.dev/toolsets/`
- Advanced tool features: `https://ai.pydantic.dev/tools-advanced/`
- MCP support: `https://ai.pydantic.dev/mcp/client/`

## 13. Short rule of thumb

When building tools for agents, aim for this:

> small surface area, explicit permissions, strong schemas, predictable outputs, and enough observability that failures are easy to understand.

If you do that consistently, your agent will scale much more cleanly than one built on broad, loosely defined helper functions.
