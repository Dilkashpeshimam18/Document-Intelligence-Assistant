from dotenv import load_dotenv

from evaluation.evaluation_runner import initialize_rag_pipeline
from agentic_rag.graph import build_agentic_rag_graph


def main():
    load_dotenv()

    hybrid_retriever, reranker, rag_generator = initialize_rag_pipeline()

    agentic_rag = build_agentic_rag_graph(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        rag_generator=rag_generator,
        max_retries=2,
    )

    print("\n========================================")
    print("Agentic RAG Assistant is ready!")
    print("Type 'exit' to quit.")
    print("========================================")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Session ended.")
            break

        if not question:
            continue

        initial_state = {
            "question": question,
            "retry_count": 0,
            "max_retries": 2,
            "documents": [],
            "generation": "",
            "documents_relevant": False,
            "answer_supported": False,
        }

        try:
            result = agentic_rag.invoke(initial_state)

            print("\nAssistant:")
            print(result.get("generation", "No answer generated."))

            print("\nRetry count:", result.get("retry_count", 0))
            print("Answer supported:", result.get("answer_supported", False))

        except Exception as error:
            print("\nAgentic RAG error:", error)


if __name__ == "__main__":
    main()
