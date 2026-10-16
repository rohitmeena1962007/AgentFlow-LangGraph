from typing import Literal
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Structured output enforced on the router LLM node."""
    route: Literal["rag", "web_search", "direct"] = Field(
        description="Use 'rag' for internal documents, 'web_search' for recent/live facts, 'direct' for greetings or follow-ups answerable from chat history."
    )
    reason: str = Field(
        description="One-sentence justification for choosing this route."
    )


class AuthRequest(BaseModel):
    """Register / login credentials payload."""
    username: str = Field(..., min_length=3, max_length=40, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str = "user"


class UserInfo(BaseModel):
    username: str
    role: str = "user"


class QueryRequest(BaseModel):
    """Incoming FastAPI payload."""
    query: str = Field(..., min_length=2, max_length=1000)
    thread_id: str = Field(default="default-session", min_length=1, max_length=100)


class Citation(BaseModel):
    source: str
    snippet: str


class QueryResponse(BaseModel):
    """Strict outgoing response contract."""
    answer: str
    route_taken: Literal["rag", "web_search", "direct"]
    route_reason: str = ""
    citations: list[Citation] = Field(default_factory=list)
    retrieval_ms: float | None = None
    latency_ms: float
    fallback_used: bool = False
    pii_redacted: list[str] = Field(default_factory=list)
    provider_used: str


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage] = Field(default_factory=list)


class ThreadListResponse(BaseModel):
    threads: list[str] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    documents: list[str] = Field(default_factory=list)
    total_chunks: int = 0
