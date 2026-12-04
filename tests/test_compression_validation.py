from dotenv import load_dotenv

load_dotenv()

from embedding.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaVectorStore
from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from generation.contextual_compressor import ContextualCompressor
from langchain_core.documents import Document


def main():
    embedding = EmbeddingModel()

    db = ChromaVectorStore(
        embedding_model=embedding.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
    )

    stored = db.vector_store.get(include=["documents", "metadatas"])

    documents = [
        Document(page_content=c, metadata=m)
        for c, m in zip(stored["documents"], stored["metadatas"])
        if c and m
    ]

    hybrid = HybridRetriever(
        vector_retriever=DocumentRetriever(db),
        bm25_retriever=BM25DocumentRetriever(documents, k=4),
    )

    reranker = CrossEncoderReranker()
    compressor = ContextualCompressor(
        model_name="gpt-4.1-mini",
        max_documents=2,
    )

    questions = [
        "What is supervised learning?",
        "What is the difference between classification and regression?",
        "Which metrics are used for classification?",
    ]

    print("\nCONTEXTUAL COMPRESSION VALIDATION")
    print("=" * 60)

    for question in questions:
        print("\nQuestion:", question)

        retrieved = hybrid.retrieve(question, k=4)
        reranked = reranker.rerank(
            query=question,
            retrieved_results=retrieved,
            top_n=4,
        )

        compressed = compressor.compress(
            query=question,
            retrieved_results=reranked,
        )

        original_chars = sum(len(item["document"].page_content) for item in reranked)

        compressed_chars = sum(
            len(item["document"].page_content) for item in compressed
        )

        print("Retrieved documents:", len(retrieved))
        print("Reranked documents:", len(reranked))
        print("Compressed documents:", len(compressed))
        print("Original characters:", original_chars)
        print("Compressed characters:", compressed_chars)

        if not compressed:
            print("WARNING: Compression returned no documents.")
        elif compressed_chars > original_chars:
            print("WARNING: Compression increased context size.")
        else:
            print("Status: COMPRESSION EXECUTED")

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
