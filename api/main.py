import os
from collections import defaultdict

from dotenv import load_dotenv

from ingestion.document_loader import DocumentIngestion
from ingestion.document_cleaner import DocumentCleaner
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.index_manager import IndexManager

from chunking.text_splitter import RecursiveChunker

from embedding.embedding_model import EmbeddingModel

from vectorstore.chroma_store import ChromaVectorStore

from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import CrossEncoderReranker

from generation.rag_chain import RAGGenerator


def main():

    load_dotenv()

    # ==========================================
    # 1. INITIALIZE COMPONENTS
    # ==========================================

    index_manager = IndexManager(manifest_path="data/index_manifest.json")

    ingestion = DocumentIngestion(data_path="data/raw")

    cleaner = DocumentCleaner()

    extractor = MetadataExtractor()

    chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)

    embedding_service = EmbeddingModel()

    vector_db = ChromaVectorStore(
        embedding_model=embedding_service.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence",
    )

    print("\n========== COMPONENTS INITIALIZED ==========")

    # ==========================================
    # 2. LOAD AND PREPARE DOCUMENTS
    # ==========================================

    documents = ingestion.load_all_documents()

    print("Loaded documents:", len(documents))

    cleaned_documents = cleaner.clean_documents(documents)

    processed_documents = extractor.extract_metadata(cleaned_documents)

    print("Processed document pages:", len(processed_documents))

    # ==========================================
    # 3. GROUP PAGES BY FILE-LEVEL DOCUMENT ID
    # ==========================================

    documents_by_id = defaultdict(list)

    for document in processed_documents:

        document_id = document.metadata.get("document_id")

        content_hash = document.metadata.get("content_hash")

        if not document_id or not content_hash:
            raise ValueError("Document is missing document_id or content_hash.")

        documents_by_id[document_id].append(document)

    # ==========================================
    # 4. INCREMENTAL INDEXING
    # ==========================================

    indexed_count = 0
    skipped_count = 0

    for document_id, file_documents in documents_by_id.items():

        content_hash = file_documents[0].metadata["content_hash"]

        # Check whether document is unchanged
        if index_manager.is_document_indexed(
            document_id=document_id, content_hash=content_hash
        ):

            print(
                f"Skipping unchanged document: "
                f"{file_documents[0].metadata['file_name']}"
            )

            skipped_count += 1
            continue

        print(f"\nProcessing: " f"{file_documents[0].metadata['file_name']}")

        # Capture existing chunk IDs before replacement
        old_chunk_ids = vector_db.get_document_chunk_ids(document_id)

        # Generate chunks for this document only
        new_chunks = chunker.split_documents(file_documents)

        if not new_chunks:
            raise RuntimeError(f"No chunks generated for document: {document_id}")

        # Verify metadata preservation
        for chunk in new_chunks:

            if chunk.metadata.get("document_id") != document_id:
                raise ValueError("Chunker did not preserve document_id.")

            if chunk.metadata.get("content_hash") != content_hash:
                raise ValueError("Chunker did not preserve content_hash.")

        # Insert new chunks first
        new_chunk_ids = vector_db.add_documents(new_chunks)

        if not new_chunk_ids:
            raise RuntimeError(f"Vector insertion failed for: {document_id}")

        # Remove old chunks, excluding IDs that still exist
        old_ids_to_delete = [
            chunk_id for chunk_id in old_chunk_ids if chunk_id not in set(new_chunk_ids)
        ]

        vector_db.delete_documents(old_ids_to_delete)

        # Update manifest only after successful replacement
        index_manager.update_document(
            document_id=document_id, content_hash=content_hash
        )

        indexed_count += 1

        print(f"Successfully indexed " f"{len(new_chunks)} chunks.")

    # ==========================================
    # 5. DETECT DELETED DOCUMENTS
    # ==========================================

    current_document_ids = set(documents_by_id.keys())

    indexed_document_ids = index_manager.get_all_document_ids()

    deleted_document_ids = indexed_document_ids - current_document_ids

    print("\nDeleted documents detected:", len(deleted_document_ids))

    for document_id in deleted_document_ids:

        deleted_chunks = vector_db.delete_document(document_id)

        index_manager.remove_document(document_id)

        print(f"Removed document {document_id}: " f"{deleted_chunks} chunks deleted.")

    # ==========================================
    # 6. INDEXING SUMMARY
    # ==========================================

    print("\n========== INDEXING SUMMARY ==========")

    print("New/modified files indexed:", indexed_count)
    print("Unchanged files skipped:", skipped_count)
    print("Deleted files removed:", len(deleted_document_ids))

    # ==========================================
    # 7. LOAD COMPLETE CHROMA CORPUS
    # ==========================================

    all_chunks = vector_db.get_all_documents()

    print("\n========== VECTOR DATABASE ==========")
    print("Total stored chunks:", len(all_chunks))

    if not all_chunks:

        print("No indexed documents available for retrieval.")
        return

    # ==========================================
    # 8. BM25 RETRIEVER
    # ==========================================

    bm25_retriever = BM25DocumentRetriever(documents=all_chunks, k=4)

    # ==========================================
    # 9. VECTOR RETRIEVER
    # ==========================================

    document_retriever = DocumentRetriever(vector_store=vector_db)

    # ==========================================
    # 10. HYBRID RETRIEVER
    # ==========================================

    hybrid_retriever = HybridRetriever(
        vector_retriever=document_retriever,
        bm25_retriever=bm25_retriever,
        rrf_constant=60,
    )

    # ==========================================
    # 11. CROSS-ENCODER RERANKER
    # ==========================================

    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
    )

    # ==========================================
    # 12. RAG GENERATOR
    # ==========================================

    rag_generator = RAGGenerator(
        model_name=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0
    )

    # ==========================================
    # 13. CONVERSATIONAL RAG
    # ==========================================

    chat_history = []

    print("\n========================================")
    print("Document Intelligence Assistant is ready!")
    print("Type 'exit' to quit.")
    print("========================================\n")

    while True:

        query = input("You: ").strip()

        if query.lower() in ["exit", "quit"]:

            print("\nChat session ended.")
            break

        if not query:
            continue

        try:

            # Rewrite follow-up question
            standalone_query = rag_generator.rewrite_question(
                question=query, chat_history=chat_history
            )

            print(f"\nRewritten query: {standalone_query}")

            # Hybrid retrieval
            retrieved_results = hybrid_retriever.retrieve(query=standalone_query, k=4)

            # Reranking
            reranked_results = reranker.rerank(
                query=standalone_query, retrieved_results=retrieved_results, top_n=4
            )

            # Generate answer
            result = rag_generator.generate_answer(
                query=standalone_query, reranked_results=reranked_results
            )

            print(f"\nAssistant: {result['answer']}")

            # Display sources
            if result["sources"]:

                print("\nSources:")

                for source in result["sources"]:

                    print(
                        f"- {source['source']} | "
                        f"{source['file_name']} | "
                        f"Page: {source['page']}"
                    )

            # Save conversation
            chat_history.append({"role": "user", "content": query})

            chat_history.append({"role": "assistant", "content": result["answer"]})

        except Exception as error:

            print(f"\nAn error occurred: {error}")

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
