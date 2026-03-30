from typing import Optional
from pydantic import BaseModel, Field


class UserPreferences(BaseModel):
    """User preferences loaded from global memory."""
    preferred_style: str = Field(default="concise", description="Response style preference")
    preferred_test_runner: str = Field(default="", description="e.g. pytest, jest")
    preferred_package_manager: str = Field(default="", description="e.g. pip, pnpm, npm")


class ConversationContext(BaseModel):
    """Context from the current conversation."""
    turn_count: int = Field(default=0)
    files_discussed: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class WorkingDirectoryContext(BaseModel):
    repo_root: str
    repo_name: str
    has_git: bool = False


class SessionContext(BaseModel):
    current_date: str
    current_time: str
    current_folder: str
    wkd_context: WorkingDirectoryContext


class AgentContext(BaseModel):
    session_context: SessionContext
    user_preferences: Optional[UserPreferences] = None
    conversation_context: Optional[ConversationContext] = None
