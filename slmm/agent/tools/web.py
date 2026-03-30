"""
WebResearchTool — orchestrator-facing tool that delegates to the
autonomous WebResearchAgent sub-agent.

Exposes a single `web_research(task)` tool to the main agent.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from pydantic_ai import FunctionToolset

from slmm.agent.tools.schema import WebResearch
from slmm.agent.web.agent import WebResearchAgent
from slmm.agent.web.browser import BrowserSession
from slmm.constants import (
    LIGHTPANDA_CDP_URL,
    MODEL_NAME,
    WEB_CONNECT_TIMEOUT_MS,
    WEB_PAGE_TIMEOUT_MS,
)
from slmm.utils.model import ModelProvider
from slmm.utils.tool_ui import tool_end, tool_mid, tool_start

if TYPE_CHECKING:
    from slmm.agent.tools.tool_context import ToolRuntimeContext


class WebResearchTool:
    def __init__(self, working_dir: str = ".", tool_context: ToolRuntimeContext | None = None):
        self.working_dir = working_dir
        self.tc = tool_context

    async def web_research(self, input: WebResearch) -> str:
        """
        Research a topic on the web using an autonomous agent.

        Provide a detailed research brief describing what you want to find.
        Optionally include a list of specific search queries to run upfront.
        The agent will autonomously search DuckDuckGo, read pages, follow links,
        and return consolidated findings. Requires a running Lightpanda browser.

        Call this tool ONCE with a comprehensive brief rather than multiple times.
        """
        summary = input.task[:60] + ("..." if len(input.task) > 60 else "")
        tool_start("web_research", summary)
        if self.tc:
            args_log = {"task": input.task}
            if input.queries:
                args_log["queries"] = input.queries
            self.tc.log_tool_call("web_research", args_log)

        t0 = time.perf_counter()

        session = BrowserSession(
            ws_url=LIGHTPANDA_CDP_URL,
            page_timeout_ms=WEB_PAGE_TIMEOUT_MS,
            connect_timeout_ms=WEB_CONNECT_TIMEOUT_MS,
        )

        try:
            await session.connect()

            model = ModelProvider().get_model(model_name=MODEL_NAME)
            logger = self.tc.logger if self.tc else None
            agent = WebResearchAgent(model=model, browser_session=session, logger=logger)

            tool_mid("researching...")
            result = await agent.run(input.task, queries=input.queries)

            duration_ms = (time.perf_counter() - t0) * 1000

            if self.tc:
                self.tc.log_tool_result("web_research", result, duration_ms)
                cr = await self.tc.compress_if_large("web_research", result)
                tool_end(f"{session.visit_count} pages visited")
                return cr.text

            tool_end(f"{session.visit_count} pages visited")
            return result

        except ConnectionError as e:
            err = str(e)
            tool_end("Lightpanda not running", error=True)
            if self.tc:
                self.tc.log_tool_result(
                    "web_research", err, (time.perf_counter() - t0) * 1000, error=True
                )
            return err

        except Exception as e:
            err = f"Web research failed: {e}"
            tool_end(str(e)[:80], error=True)
            if self.tc:
                self.tc.log_tool_result(
                    "web_research", err, (time.perf_counter() - t0) * 1000, error=True
                )
            return err

        finally:
            await session.close()

    def return_tool_set(self) -> FunctionToolset:
        return FunctionToolset(tools=[self.web_research], strict=True)
