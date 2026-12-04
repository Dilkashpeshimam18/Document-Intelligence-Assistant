from langgraph.graph import StateGraph, START, END

from agentic_rag.state import AgenticRAGState
from agentic_rag.nodes import AgenticRAGNodes


def build_agentic_rag_graph(
    hybrid_retriever,
    reranker,
    rag_generator,
    max_retries=2,
):
    nodes = AgenticRAGNodes(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        rag_generator=rag_generator,
        max_retries=max_retries,
    )

    workflow = StateGraph(AgenticRAGState)

    # Register nodes.
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("grade_documents", nodes.grade_documents)
    workflow.add_node("rewrite_question", nodes.rewrite_question)
    workflow.add_node("generate", nodes.generate)
    workflow.add_node("grade_answer", nodes.grade_answer)

    # Starting point.
    workflow.add_edge(START, "retrieve")

    # Retrieval -> document grading.
    workflow.add_edge("retrieve", "grade_documents")

    # Route according to document relevance.
    def route_documents(state):
        if state.get("documents_relevant", False):
            return "generate"

        if state.get("retry_count", 0) < max_retries:
            return "rewrite_question"

        return "generate"

    workflow.add_conditional_edges(
        "grade_documents",
        route_documents,
        {
            "generate": "generate",
            "rewrite_question": "rewrite_question",
        },
    )

    # Rewrite -> retrieve again.
    workflow.add_edge("rewrite_question", "retrieve")

    # Generate -> answer grading.
    workflow.add_edge("generate", "grade_answer")

    # Final answer routing.
    def route_answer(state):
        if state.get("answer_supported", False):
            return "end"

        if state.get("retry_count", 0) < max_retries:
            return "rewrite_question"

        return "end"

    workflow.add_conditional_edges(
        "grade_answer",
        route_answer,
        {
            "end": END,
            "rewrite_question": "rewrite_question",
        },
    )

    return workflow.compile()
