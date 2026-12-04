import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from evaluation.dataset import EvaluationDataset
from evaluation.ragas_evaluator import RAGASEvaluator

from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from vectorstore.parent_store import SQLiteParentStore

from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from retrieval.parent_child_retriever import ParentChildRetriever
from retrieval.query_decomposer import QueryDecomposer

from generation.rag_chain import RAGGenerator
from generation.contextual_compressor import ContextualCompressor

# ---------------------------------------------------------
# 1. EXPERIMENT CONFIGURATIONS
# ---------------------------------------------------------

EXPERIMENTS = {
    "baseline": {
        "parent_child": False,
        "compression": False,
        "decomposition": False,
    },
    "parent_child": {
        "parent_child": True,
        "compression": False,
        "decomposition": False,
    },
    "compression": {
        "parent_child": True,
        "compression": True,
        "decomposition": False,
    },
    "full_advanced": {
        "parent_child": True,
        "compression": True,
        "decomposition": True,
    },
}


# ---------------------------------------------------------
# 2. INITIALIZE COMPONENTS
# ---------------------------------------------------------


def initialize_components():

    print("Initializing RAG components...")

    embedding_service = EmbeddingModel()

    vector_db = ChromaVectorStore(
        embedding_model=embedding_service.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
    )

    all_chunks = vector_db.get_all_documents()

    if not all_chunks:
        raise RuntimeError("No documents found in document_intelligence_v2.")

    print(f"Loaded {len(all_chunks)} child chunks.")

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

    parent_store = SQLiteParentStore(database_path="data/parent_store_v2.db")

    if parent_store.count() == 0:
        raise RuntimeError(
            "Parent store is empty. Run api.main first to index documents."
        )

    parent_child_retriever = ParentChildRetriever(
        hybrid_retriever=hybrid_retriever,
        parent_store=parent_store,
    )

    query_decomposer = QueryDecomposer(
        model_name="gpt-4.1-mini",
        max_subqueries=3,
    )

    contextual_compressor = ContextualCompressor(
        model_name="gpt-4.1-mini",
        max_documents=2,
    )

    return {
        "hybrid_retriever": hybrid_retriever,
        "reranker": reranker,
        "rag_generator": rag_generator,
        "parent_child_retriever": parent_child_retriever,
        "query_decomposer": query_decomposer,
        "contextual_compressor": contextual_compressor,
    }


# ---------------------------------------------------------
# 3. CONTEXT EXTRACTION
# ---------------------------------------------------------


def extract_contexts(result):

    return [source["content"] for source in result["sources"] if source.get("content")]


# ---------------------------------------------------------
# 4. COMMON RESULT MERGING
# ---------------------------------------------------------


def merge_parent_results(results):

    combined_results = {}

    for result in results:

        document = result["document"]
        parent_id = document.metadata.get("parent_id")

        if not parent_id:
            continue

        if (
            parent_id not in combined_results
            or result["rrf_score"] > combined_results[parent_id]["rrf_score"]
        ):
            combined_results[parent_id] = result

    return sorted(
        combined_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


# ---------------------------------------------------------
# 5. CONFIGURABLE EXPERIMENT RUNNER
# ---------------------------------------------------------


def run_experiment(question, components, config):

    retrieval_start = time.perf_counter()

    stage_timings = {
        "decomposition": 0.0,
        "retrieval": 0.0,
        "reranking": 0.0,
        "compression": 0.0,
    }

    # -----------------------------------------------------
    # A. QUERY DECOMPOSITION
    # -----------------------------------------------------

    if config["decomposition"]:

        stage_start = time.perf_counter()

        subqueries = components["query_decomposer"].decompose(question)

        stage_timings["decomposition"] = time.perf_counter() - stage_start

    else:

        subqueries = [question]

    # -----------------------------------------------------
    # B. RETRIEVAL
    # -----------------------------------------------------

    stage_start = time.perf_counter()

    all_results = []

    for subquery in subqueries:

        if config["parent_child"]:

            results = components["parent_child_retriever"].retrieve(
                query=subquery,
                k=4,
                metadata_filter=None,
            )

        else:

            results = components["hybrid_retriever"].retrieve(
                query=subquery,
                k=4,
                metadata_filter=None,
            )

        all_results.extend(results)

    if config["parent_child"]:

        retrieved_results = merge_parent_results(all_results)

    else:

        # Merge duplicate child documents returned by different subqueries.
        retrieved_results = merge_child_results(all_results)

    retrieved_results = retrieved_results[:8]

    stage_timings["retrieval"] = time.perf_counter() - stage_start

    # -----------------------------------------------------
    # C. RERANKING
    # -----------------------------------------------------

    stage_start = time.perf_counter()

    reranked_results = components["reranker"].rerank(
        query=question,
        retrieved_results=retrieved_results,
        top_n=4,
    )

    stage_timings["reranking"] = time.perf_counter() - stage_start

    # -----------------------------------------------------
    # D. CONTEXTUAL COMPRESSION
    # -----------------------------------------------------

    final_results = reranked_results

    if config["compression"]:

        stage_start = time.perf_counter()

        compressed_results = components["contextual_compressor"].compress(
            query=question,
            retrieved_results=reranked_results,
        )

        # Preserve the original results if compression returns nothing.
        if compressed_results:
            final_results = compressed_results

        stage_timings["compression"] = time.perf_counter() - stage_start

    retrieval_latency = time.perf_counter() - retrieval_start

    # -----------------------------------------------------
    # E. GENERATION
    # -----------------------------------------------------

    generation_start = time.perf_counter()

    result = components["rag_generator"].generate_answer(
        query=question,
        reranked_results=final_results,
    )

    generation_latency = time.perf_counter() - generation_start

    print("\nStage performance:")

    for stage, latency in stage_timings.items():
        print(f"{stage:<25}: {latency:.3f}s")

    print(f"{'Total retrieval':<25}: {retrieval_latency:.3f}s")
    print(f"{'Generation':<25}: {generation_latency:.3f}s")
    print(f"{'Subqueries':<25}: {len(subqueries)}")
    print(f"{'Retrieved documents':<25}: {len(retrieved_results)}")
    print(f"{'Final context documents':<25}: {len(final_results)}")

    return {
        "question": question,
        "answer": result["answer"],
        "contexts": extract_contexts(result),
        "retrieval_latency_seconds": retrieval_latency,
        "generation_latency_seconds": generation_latency,
        "stage_timings": stage_timings,
    }


# ---------------------------------------------------------
# 6. MERGE CHILD RESULTS
# ---------------------------------------------------------


def merge_child_results(results):

    combined_results = {}

    for result in results:

        document = result["document"]

        metadata = document.metadata

        document_key = (
            metadata.get("document_id"),
            metadata.get("child_id"),
            metadata.get("start_index"),
            document.page_content,
        )

        if (
            document_key not in combined_results
            or result["rrf_score"] > combined_results[document_key]["rrf_score"]
        ):
            combined_results[document_key] = result

    return sorted(
        combined_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


# ---------------------------------------------------------
# 7. EVALUATION
# ---------------------------------------------------------


def evaluate_experiment(name, samples, evaluator):

    print("\n" + "=" * 65)
    print(f"RAGAS EVALUATION: {name.upper()}")
    print("=" * 65)

    result = evaluator.evaluate(samples)

    result_df = result.to_pandas()

    output_dir = Path("data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    result_df["retrieval_latency_seconds"] = [
        item["retrieval_latency_seconds"] for item in samples
    ]

    result_df["generation_latency_seconds"] = [
        item["generation_latency_seconds"] for item in samples
    ]

    # Store experiment identity with every row.
    result_df["experiment"] = name

    output_path = output_dir / f"ablation_{name}.csv"

    result_df.to_csv(output_path, index=False)

    print(f"Saved: {output_path.resolve()}")

    return result_df


# ---------------------------------------------------------
# 8. METRIC AGGREGATION
# ---------------------------------------------------------


def get_average_metrics(result_df):

    numeric_columns = result_df.select_dtypes(include="number")

    return numeric_columns.mean()


# ---------------------------------------------------------
# 9. MAIN ABLATION PIPELINE
# ---------------------------------------------------------


def main():

    load_dotenv()

    dataset_loader = EvaluationDataset()

    test_cases = dataset_loader.load_dataset()

    if not test_cases:
        raise RuntimeError("Evaluation dataset is empty.")

    print(f"Loaded {len(test_cases)} evaluation questions.")

    components = initialize_components()

    experiment_results = {}

    # Use the same evaluator configuration for all experiments.

    for experiment_name, config in EXPERIMENTS.items():

        print("\n" + "#" * 70)
        print(f"STARTING EXPERIMENT: {experiment_name.upper()}")
        print("#" * 70)

        evaluator = RAGASEvaluator(model_name="gpt-4.1-mini")

        samples = []

        for index, item in enumerate(test_cases, start=1):

            question = item["question"]

            print("\n" + "=" * 65)
            print(f"{experiment_name.upper()} - QUESTION {index}/{len(test_cases)}")
            print("Question:", question)

            result = run_experiment(
                question=question,
                components=components,
                config=config,
            )

            result["ground_truth"] = item["ground_truth"]

            samples.append(result)

        experiment_df = evaluate_experiment(
            experiment_name,
            samples,
            evaluator,
        )

        experiment_results[experiment_name] = experiment_df

    # -----------------------------------------------------
    # 10. COMBINED COMPARISON
    # -----------------------------------------------------

    comparison_data = {}

    for experiment_name, result_df in experiment_results.items():

        comparison_data[experiment_name] = get_average_metrics(result_df)

    comparison = pd.DataFrame(comparison_data)

    output_dir = Path("data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = output_dir / "ablation_comparison.csv"

    comparison.to_csv(comparison_path)

    print("\n" + "=" * 75)
    print("ADVANCED RAG ABLATION STUDY")
    print("=" * 75)

    print(comparison.round(4).to_string())

    print(f"\nComparison saved to: {comparison_path.resolve()}")

    # -----------------------------------------------------
    # 11. SUMMARY
    # -----------------------------------------------------

    print("\nAblation experiments completed.")

    print("\nGenerated files:")

    for experiment_name in EXPERIMENTS:

        print(f"data/evaluation/ablation_{experiment_name}.csv")

    print("data/evaluation/ablation_comparison.csv")


if __name__ == "__main__":
    main()
