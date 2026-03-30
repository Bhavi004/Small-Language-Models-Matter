from pydantic import BaseModel, Field
from pydantic_ai import Agent
from slmm.constants import TEMPLATE_DIR
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt


class FormattedResponse(BaseModel):
    response: str = Field(
        default="",
        description="The final user-facing response extracted from the raw model output",
    )
    response_completed: bool = Field(
        default=False,
        description="Whether the raw output contained a complete answer for the user",
    )


class ResponseFormatter:
    def __init__(self, model_name: str):
        self.model = ModelProvider().get_model(model_name=model_name)
        self.agent = Agent(
            model=self.model,
            output_type=FormattedResponse,
            end_strategy="exhaustive",
            output_retries=5,
        )

    def get_formatting_instructions(self, user_query: str, raw_output: str):
        return get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="response-formatter.j2",
            prompt_args={
                "user_query": user_query,
                "raw_output": raw_output,
            },
        )

    async def format_response(self, user_query: str, raw_output: str) -> FormattedResponse:
        instructions = self.get_formatting_instructions(
            user_query=user_query,
            raw_output=raw_output,
        )

        response = await self.agent.run(
            raw_output,
            instructions=instructions,
        )

        return response.output
