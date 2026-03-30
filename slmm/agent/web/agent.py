"""
WebResearchAgent — an autonomous PydanticAI sub-agent that searches
and crawls the web using Lightpanda via BrowserSession.

The orchestrator delegates research tasks to this agent.
It runs its own tool-use loop: search → read pages → follow links → summarize.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, List

from pydantic import BaseModel, Field
from pydantic_ai import Agent, FunctionToolset

from slmm.agent.web.browser import BrowserSession
from slmm.constants import TEMPLATE_DIR
from slmm.utils.prompt_utils import get_system_prompt
from slmm.utils.tool_ui import tool_mid

if TYPE_CHECKING:
    from slmm.utils.logger import SessionLogger


# ── Schemas for the sub-agent's own tools ──


class SearchWeb(BaseModel):
    query: str = Field(
        description="The search query for DuckDuckGo. Be specific and include the year for time-sensitive topics."
    )


class MultiSearchWeb(BaseModel):
    queries: List[str] = Field(
        description=(
            "A list of 2-4 search queries to run. Use this to explore a topic "
            "from different angles or try query variations simultaneously."
        ),
        min_length=1,
        max_length=6,
    )


class VisitPage(BaseModel):
    url: str = Field(
        description="The full URL to visit. Must start with http:// or https://."
    )


# ── Formatting helpers ──

_MAX_PAGE_TEXT_CHARS = 3000
_MAX_LINKS_SHOWN = 15


def _format_search_results(results: list[dict], query: str = "") -> str:
    if not results:
        return f"No search results found for '{query}'."

    # Check for CAPTCHA response
    if results[0].get("title") == "CAPTCHA":
        return results[0].get("snippet", "Search blocked by CAPTCHA.")

    label = f" for '{query}'" if query else ""
    lines = [f"── Search results{label} ({len(results)}) ──\n"]
    for r in results:
        lines.append(f"{r['rank']}. {r['title']}")
        lines.append(f"   URL: {r['url']}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet']}")
        lines.append("")
    return "\n".join(lines)


def _format_page(data: dict) -> str:
    if data.get("error"):
        return data.get("text", "Error loading page.")

    title = data.get("title", "")
    text = data.get("text", "")
    links = data.get("links", [])
    url = data.get("url", "")

    # Truncate long pages
    if len(text) > _MAX_PAGE_TEXT_CHARS:
        text = text[:_MAX_PAGE_TEXT_CHARS] + f"\n\n[...truncated, {len(text)} chars total]"

    parts = [f"── {title} ──", f"URL: {url}", ""]
    if text:
        parts.append(text)
    else:
        parts.append("(No text content extracted from this page.)")

    if links:
        parts.append(f"\n── Links on this page ({len(links)} shown) ──")
        for i, link in enumerate(links[:_MAX_LINKS_SHOWN], 1):
            parts.append(f"  {i}. [{link['text'][:60]}]({link['href']})")

    return "\n".join(parts)


class WebResearchAgent:
    """
    Autonomous web research sub-agent.

    Given a research task, it uses DuckDuckGo search and page crawling
    (via Lightpanda) to find and return relevant information.
    """

    def __init__(
        self,
        model,
        browser_session: BrowserSession,
        logger: SessionLogger | None = None,
    ):
        self.browser = browser_session
        self.logger = logger

        toolset = FunctionToolset(
            tools=[self.search, self.multi_search, self.visit_page, self.go_back],
            strict=True,
        )
        self.agent = Agent(
            model=model,
            toolsets=[toolset],
            end_strategy="exhaustive",
            output_retries=3,
        )

    def _log(self, event: str, tool_name: str, detail, duration_ms: float = 0, error: bool = False):
        """Log sub-agent tool calls to the session logger."""
        if not self.logger:
            return
        try:
            self.logger.log_web_agent_tool(
                event=event,
                tool_name=tool_name,
                detail=detail,
                duration_ms=duration_ms,
                error=error,
            )
        except Exception:
            pass  # Never let logging break the research flow

    async def search(self, input: SearchWeb) -> str:
        """
        Search the web using DuckDuckGo.

        Returns ranked results with titles, URLs, and snippets.
        Use this to find relevant pages before visiting them.
        Include the current year in queries for time-sensitive topics.
        """
        self._log("call", "search", {"query": input.query})
        t0 = time.perf_counter()

        tool_mid(f"searching: '{input.query}'")
        results = await self.browser.search_ddg(input.query)
        formatted = _format_search_results(results, input.query)

        self._log("result", "search", formatted, (time.perf_counter() - t0) * 1000)
        return formatted

    async def multi_search(self, input: MultiSearchWeb) -> str:
        """
        Run multiple search queries and return combined results.

        Use this when you want to explore a topic from different angles,
        try query variations, or gather broader information efficiently.
        """
        self._log("call", "multi_search", {"queries": input.queries})
        t0 = time.perf_counter()

        tool_mid(f"multi-searching: {len(input.queries)} queries")
        all_sections = []
        for query in input.queries:
            tool_mid(f"  -> '{query}'")
            results = await self.browser.search_ddg(query)
            all_sections.append(_format_search_results(results, query))

        combined = "\n\n".join(all_sections)
        self._log("result", "multi_search", combined, (time.perf_counter() - t0) * 1000)
        return combined

    async def visit_page(self, input: VisitPage) -> str:
        """
        Visit a URL, render JavaScript, and extract the page content.

        Returns the page title, text content, and a list of links on the page.
        Use this to read the content of pages found via search.
        """
        if not input.url.startswith(("http://", "https://")):
            return f"Invalid URL: '{input.url}'. Must start with http:// or https://."

        if self.browser.visit_count >= self.browser.max_visits:
            return (
                f"Page visit limit reached ({self.browser.max_visits}). "
                f"Summarize your findings with the information you have so far."
            )

        self._log("call", "visit_page", {"url": input.url})
        t0 = time.perf_counter()

        tool_mid(f"visiting: {input.url[:70]}")
        data = await self.browser.navigate(input.url)
        formatted = _format_page(data)

        self._log(
            "result", "visit_page", formatted,
            (time.perf_counter() - t0) * 1000,
            error=bool(data.get("error")),
        )
        return formatted

    async def go_back(self) -> str:
        """
        Go back to the previous page.

        Useful for returning to search results after reading a page,
        or navigating back through a chain of links.
        """
        data = await self.browser.go_back()
        if data is None:
            return "No previous page in history."
        return _format_page(data)

    async def run(self, task: str, queries: list[str] | None = None) -> str:
        """Execute a research task and return findings.

        Args:
            task: A detailed description of what to research.
            queries: Optional list of specific search queries to run upfront.
        """
        t0 = time.perf_counter()

        # Log sub-agent start
        if self.logger:
            try:
                self.logger.log_web_agent_start(task, queries)
            except Exception:
                pass

        # If queries provided, prepend them to the task so the sub-agent runs them first
        effective_task = task
        if queries:
            queries_block = "\n".join(f"  - {q}" for q in queries)
            effective_task = (
                f"{task}\n\n"
                f"Start by running these search queries (use multi_search):\n{queries_block}"
            )

        now = datetime.now()
        instructions = get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="web-research.j2",
            prompt_args={
                "max_pages": self.browser.max_visits,
                "current_date": now.strftime("%Y-%m-%d"),
                "current_year": now.strftime("%Y"),
            },
        )

        error_msg = None
        try:
            result = await self.agent.run(effective_task, instructions=instructions)
            output = result.output
        except Exception as e:
            error_msg = str(e)
            raise
        finally:
            duration_ms = (time.perf_counter() - t0) * 1000
            if self.logger:
                try:
                    self.logger.log_web_agent_end(
                        pages_visited=self.browser.visit_count,
                        duration_ms=duration_ms,
                        result_chars=len(output) if error_msg is None else 0,
                        error=error_msg,
                    )
                except Exception:
                    pass

        return output
