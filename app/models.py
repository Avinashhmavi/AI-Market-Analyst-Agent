from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QARequest(BaseModel):
    """Request model for Q&A endpoint."""
    question: str = Field(..., description="The question to answer")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class QAResponse(BaseModel):
    """Response model for Q&A endpoint."""
    answer: str = Field(..., description="The generated answer")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Source chunks used")
    query_type: str = Field(default="QA", description="Type of query")


class SummaryRequest(BaseModel):
    """Request model for summary endpoint."""
    top_k: int = Field(default=10, ge=1, le=50, description="Number of chunks to retrieve")


class SummaryResponse(BaseModel):
    """Response model for summary endpoint."""
    summary: str = Field(..., description="The generated summary")
    query_type: str = Field(default="SUMMARY", description="Type of query")


class ExtractRequest(BaseModel):
    """Request model for extract endpoint."""
    pass  # No parameters needed, extracts from full document


class ExtractResponse(BaseModel):
    """Response model for extract endpoint."""
    data: Dict[str, Any] = Field(..., description="Extracted structured data")
    query_type: str = Field(default="EXTRACT", description="Type of query")


class RouteRequest(BaseModel):
    """Request model for route endpoint."""
    query: str = Field(..., description="User query to route")


class RouteResponse(BaseModel):
    """Response model for route endpoint."""
    route: str = Field(..., description="Route classification: QA, SUMMARY, or EXTRACT")
    confidence: Optional[str] = Field(None, description="Confidence level if available")
    result: Optional[Dict[str, Any]] = Field(None, description="The result from routed endpoint")

