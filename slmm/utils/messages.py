"""
Sanitize PydanticAI message history for Ollama compatibility.

Ollama's OpenAI-compatible API rejects assistant messages with `content: null`.
PydanticAI sets `content: null` when a ModelResponse has only ThinkingParts
and no TextParts. This module strips ThinkingParts from the history so the
serialized messages always have text content.
"""

import dataclasses
from pydantic_ai.messages import ModelResponse, ThinkingPart, TextPart


def sanitize_history(messages: list) -> list:
    """
    Clean message history so it can be safely sent back to Ollama.

    - Removes ThinkingPart from ModelResponse (Ollama doesn't support it)
    - If a ModelResponse becomes empty after filtering, injects a placeholder TextPart
    - Leaves all other message types untouched
    """
    clean = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            filtered_parts = [p for p in msg.parts if not isinstance(p, ThinkingPart)]

            if not filtered_parts:
                # Response had ONLY thinking — inject a minimal text part
                # so the serializer doesn't set content=None
                filtered_parts = [TextPart(content="(thinking)")]

            clean.append(dataclasses.replace(msg, parts=filtered_parts))
        else:
            clean.append(msg)
    return clean
