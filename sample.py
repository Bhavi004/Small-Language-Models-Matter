import asyncio
import os
from datetime import datetime

from context import AgentContext, SessionContext
from pydantic_ai import Agent

from constants import (
    DEFAULT_CONTAINER_NAME,
    MODEL_NAME,
    OUTPUT_DIR,
    SYSTEM_PROMPT,
    TEMPLATE_DIR,
)
from database.postgres import PostgresDB
from sandbox.service import SandboxService
from tools.tools import get_agent_tools
from utils.model import ModelProvider
from utils.prompt_utils import get_system_prompt


class Orchestrator:
    def __init__(self, use_database: bool = True):
        # ========== SERVICES ==========
        self.sandbox = SandboxService(container_name=DEFAULT_CONTAINER_NAME)
        self.database = PostgresDB(port=5433) if use_database else None

        # ========== MODEL + TOOLS ==========
        self.model = ModelProvider().get_model(model_name=MODEL_NAME)
        self.toolsets = get_agent_tools()

        # ========== CONTEXT ==========
        self.agent_context = AgentContext(
            sandbox=self.sandbox,
            database=self.database,
            session_context=self._create_session_context(),
        )

        # ========== CREATE AGENT ==========
        self.agent = Agent(
            model=self.model,
            deps_type=AgentContext,
            toolsets=[self.toolsets],
            history_processors=[
                self.agent_context.conversation_context.truncate_messages,
            ],
            end_strategy="exhaustive",
            output_retries=5,
        )

    def _create_session_context(self) -> SessionContext:
        """Creates a SessionContext with the current date and time."""
        now = datetime.now()
        return SessionContext(
            current_date=now.strftime("%Y-%m-%d"),
            current_time=now.strftime("%H:%M:%S"),
            current_day=now.strftime("%A"),
        )

    def get_db_info(self) -> str:
        """Fetch schema summary directly from the DB service if available."""
        if self.database:
            print("Fetching live database schema summary...")
            return self.database.get_schema_summary()

        summary_path = OUTPUT_DIR / "db_summary.json"
        if summary_path.exists():
            with open(summary_path, "r") as f:
                return f.read()
        return "No database info available."

    def get_current_system_prompt(self) -> str:
        """Generate system prompt with current context"""
        print("Refreshing System Prompt...")
        # Update the session context with the very latest time for each turn
        self.agent_context.session_context = self._create_session_context()

        return get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path=SYSTEM_PROMPT,
            prompt_args={
                "db_info": self.get_db_info(),
                "tools_info": "",
                "session_context": self.agent_context.session_context,
            },
        )

    async def run_main_agent(self):
        print("\n\033[92mHi! I am your AI Agent. How can I help you today?\033[0m")
        print("(Type 'exit' or 'quit' to stop)\n")

        user_query = input("Enter Query : ")
        while user_query.lower() not in ["exit", "quit"]:
            message_history = self.agent_context.conversation_context.all_history
            current_instructions = self.get_current_system_prompt()

            try:
                with self.agent.sequential_tool_calls():
                    if not message_history:
                        print("\n[Agent] Starting new conversation...")
                        response = await self.agent.run(
                            user_query,
                            deps=self.agent_context,
                            instructions=current_instructions,
                        )
                    else:
                        print(
                            f"\n[Agent] Continuing conversation ({len(message_history)} messages)..."
                        )
                        response = await self.agent.run(
                            user_query,
                            deps=self.agent_context,
                            message_history=message_history,
                            instructions=current_instructions,
                        )

                print("\n\033[36m" + "RESPONSE:" + "\033[0m")
                print(response.output)

                self.agent_context.conversation_context.all_history = (
                    response.all_messages()
                )

            except Exception as e:
                print(f"\033[91mError during agent execution: {e}\033[0m")

            print("-" * 40)
            user_query = input("Enter Query : ")


if __name__ == "__main__":
    orchestrator = Orchestrator(use_database=False)
    asyncio.run(orchestrator.run_main_agent())
