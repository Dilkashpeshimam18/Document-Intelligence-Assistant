from pathlib import Path

from dotenv import load_dotenv

from evaluation.dataset import EvaluationDataset
from evaluation.ragas_evaluator import RAGASEvaluator

from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore

from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import CrossEncoderReranker

from generation.rag_chain import RAGGenerator


def initialize_rag_pipeline():
    """Initialize the existing RAG components without re-indexing files."""

    embedding_service = EmbeddingModel()

    vector_db = ChromaVectorStore(
        embedding_model=embedding_service.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence",
    )

    all_chunks = vector_db.get_all_documents()

    if not all_chunks:
        raise RuntimeError("No documents found in ChromaDB. Index documents first.")

    print(f"Loaded {len(all_chunks)} chunks from ChromaDB.")

    bm25_retriever = BM25DocumentRetriever(
        documents=all_chunks,
        k=4,
    )

    document_retriever = DocumentRetriever(vector_store=vector_db)

    hybrid_retriever = HybridRetriever(
        vector_retriever=document_retriever,
        bm25_retriever=bm25_retriever,
        rrf_constant=60,
    )

    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )

    rag_generator = RAGGenerator(
        model_name="gpt-4.1-mini",
        temperature=0,
    )

    return hybrid_retriever, reranker, rag_generator


def save_results(result, output_path="data/evaluation/ragas_results.csv"):
    """Save and display RAGAS evaluation results."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    result_df = result.to_pandas()
    result_df.to_csv(output, index=False)

    print(f"\nEvaluation results saved to: {output.resolve()}")

    print("\nPer-question scores:")
    print(result_df.to_string(index=False))

    print("\nAverage scores:")

    # EvaluationResult supports to_pandas().
    # Calculate averages from the numeric score columns.
    numeric_columns = result_df.select_dtypes(include="number")

    average_scores = numeric_columns.mean()

    for metric, score in average_scores.items():
        print(f"{metric}: {score:.4f}")


def main():
    load_dotenv()

    # 1. Load evaluation questions.
    dataset_loader = EvaluationDataset()
    test_cases = dataset_loader.load_dataset()

    # 2. Initialize the existing RAG pipeline.
    hybrid_retriever, reranker, rag_generator = initialize_rag_pipeline()

    # 3. Generate actual answers and collect actual contexts.
    samples = []

    for index, item in enumerate(test_cases, start=1):
        question = item["question"]

        print("\n" + "=" * 60)
        print(f"Evaluating question {index}/{len(test_cases)}")
        print("Question:", question)

        # Retrieve relevant documents.
        retrieved_results = hybrid_retriever.retrieve(
            query=question,
            k=4,
        )

        # Rerank retrieved documents.
        reranked_results = reranker.rerank(
            query=question,
            retrieved_results=retrieved_results,
            top_n=4,
        )

        # Generate the answer using the existing RAGGenerator.
        result = rag_generator.generate_answer(
            query=question,
            reranked_results=reranked_results,
        )

        generated_answer = result["answer"]

        # Collect the exact chunks selected by build_context().
        retrieved_contexts = [
            source["content"] for source in result["sources"] if source.get("content")
        ]

        samples.append(
            {
                "question": question,
                "answer": generated_answer,
                "contexts": retrieved_contexts,
                "ground_truth": item["ground_truth"],
            }
        )

        print("Generated answer:", generated_answer)
        print("Retrieved context chunks:", len(retrieved_contexts))

    # 4. Run RAGAS evaluation.
    print("\n" + "=" * 60)
    print("STARTING RAGAS EVALUATION")
    print("=" * 60)

    evaluator = RAGASEvaluator()
    evaluation_result = evaluator.evaluate(samples)

    # 5. Save evaluation results.
    save_results(evaluation_result)


if __name__ == "__main__":
    main()
