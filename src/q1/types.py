from typing import Any, Dict, List, Optional, TypedDict


class RAGState(TypedDict, total=False):
    query: str
    retrieved_chunks: List[Dict[str, Any]]
    draft_answer: str
    final_answer: str
    citations: List[str]
    error: Optional[str]
