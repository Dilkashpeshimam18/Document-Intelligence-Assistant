from typing import TypedDict, List, Optional, Any


class AgenticRAGState(TypedDict, total=False):
    question: str
    rewritten_question: str

    documents: List[Any]
    generation: str

    documents_relevant: bool
    answer_supported: bool

    retry_count: int
    max_retries: int

    error: Optional[str]
