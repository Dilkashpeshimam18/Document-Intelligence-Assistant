from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from retrieval.retriever import DocumentRetriever


def main():
    embedding = EmbeddingModel()

    db = ChromaVectorStore(
        embedding_model=embedding.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
    )

    retriever = DocumentRetriever(db)

    query = "What is supervised learning?"

    test_cases = [
        {
            "name": "Filter by TXT filename",
            "filter": {"file_name": "machine_learning_notes.txt"},
            "expected_file": "machine_learning_notes.txt",
            "expected_count": 3,
        },
        {
            "name": "Filter by DOCX filename",
            "filter": {"file_name": "rag_fundamentals_sample.docx"},
            "expected_file": "rag_fundamentals_sample.docx",
            "expected_count": 3,
        },
        {
            "name": "Filter by file type",
            "filter": {"file_type": "txt"},
            "expected_file": "machine_learning_notes.txt",
            "expected_count": 3,
        },
        {
            "name": "Filter with nonexistent filename",
            "filter": {"file_name": "missing_document.pdf"},
            "expected_file": None,
            "expected_count": 0,
        },
    ]

    print("\nVECTOR METADATA FILTERING TESTS")
    print("=" * 60)

    for test in test_cases:
        results = retriever.similarity_search(
            query=query,
            k=test["expected_count"] or 3,
            metadata_filter=test["filter"],
        )

        files = {doc.metadata.get("file_name") for doc in results}

        passed = len(results) == test["expected_count"] and (
            test["expected_file"] is None or files == {test["expected_file"]}
        )

        print(f"\nTest: {test['name']}")
        print("Filter:", test["filter"])
        print("Results:", len(results))
        print("Files:", files)
        print("Status:", "PASSED" if passed else "FAILED")

    print("\nTesting completed.")


if __name__ == "__main__":
    main()
