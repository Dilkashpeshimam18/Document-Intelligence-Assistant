from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from retrieval.bm25_retriever import BM25DocumentRetriever


def main():
    embedding = EmbeddingModel()

    db = ChromaVectorStore(
        embedding_model=embedding.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
    )

    # Get the complete document collection from ChromaDB.
    stored_data = db.vector_store.get(include=["documents", "metadatas"])

    from langchain_core.documents import Document

    documents = [
        Document(
            page_content=content,
            metadata=metadata,
        )
        for content, metadata in zip(
            stored_data["documents"],
            stored_data["metadatas"],
        )
        if content is not None and metadata is not None
    ]

    bm25 = BM25DocumentRetriever(documents, k=3)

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
            "name": "TXT file type filter",
            "filter": {"file_type": "txt"},
            "expected_file": "machine_learning_notes.txt",
        },
        {
            "name": "Nonexistent filename filter",
            "filter": {"file_name": "missing_document.pdf"},
            "expected_file": None,
        },
    ]

    print("\nBM25 METADATA FILTERING TESTS")
    print("=" * 60)

    for test in test_cases:
        results = bm25.search(
            query=query,
            metadata_filter=test["filter"],
        )

        files = {doc.metadata.get("file_name") for doc in results}

        passed = (test["expected_file"] is None and len(results) == 0) or (
            test["expected_file"] is not None
            and len(results) > 0
            and files == {test["expected_file"]}
        )

        print(f"\nTest: {test['name']}")
        print("Filter:", test["filter"])
        print("Results:", len(results))
        print("Files:", files)
        print("Status:", "PASSED" if passed else "FAILED")

    print("\nBM25 testing completed.")


if __name__ == "__main__":
    main()
