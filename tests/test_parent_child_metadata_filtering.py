from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from vectorstore.parent_store import SQLiteParentStore
from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.parent_child_retriever import ParentChildRetriever
from langchain_core.documents import Document


def main():
    embedding = EmbeddingModel()

    db = ChromaVectorStore(
        embedding_model=embedding.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
    )

    stored_data = db.vector_store.get(include=["documents", "metadatas"])

    documents = [
        Document(page_content=content, metadata=metadata)
        for content, metadata in zip(
            stored_data["documents"],
            stored_data["metadatas"],
        )
        if content is not None and metadata is not None
    ]

    vector_retriever = DocumentRetriever(db)
    bm25_retriever = BM25DocumentRetriever(documents, k=4)

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
    )

    parent_store = SQLiteParentStore(database_path="data/parent_store_v2.db")

    parent_child_retriever = ParentChildRetriever(
        hybrid_retriever=hybrid_retriever,
        parent_store=parent_store,
    )

    query = "What is supervised learning?"

    test_cases = [
        {
            "name": "TXT filename filter",
            "filter": {"file_name": "machine_learning_notes.txt"},
            "expected_file": "machine_learning_notes.txt",
        },
        {
            "name": "DOCX filename filter",
            "filter": {"file_name": "rag_fundamentals_sample.docx"},
            "expected_file": "rag_fundamentals_sample.docx",
        },
        {
            "name": "Nonexistent filename filter",
            "filter": {"file_name": "missing_document.pdf"},
            "expected_file": None,
        },
    ]

    print("\nPARENT-CHILD METADATA FILTERING TESTS")
    print("=" * 65)

    for test in test_cases:
        results = parent_child_retriever.retrieve(
            query=query,
            k=4,
            metadata_filter=test["filter"],
        )

        files = {result["document"].metadata.get("file_name") for result in results}

        passed = (test["expected_file"] is None and len(results) == 0) or (
            test["expected_file"] is not None
            and len(results) > 0
            and files == {test["expected_file"]}
        )

        print(f"\nTest: {test['name']}")
        print("Filter:", test["filter"])
        print("Parent results:", len(results))
        print("Files:", files)
        print("Status:", "PASSED" if passed else "FAILED")

    print("\nParent-child testing completed.")


if __name__ == "__main__":
    main()
