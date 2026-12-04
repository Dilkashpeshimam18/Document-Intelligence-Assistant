import os
from collections import defaultdict

from dotenv import load_dotenv

from ingestion.document_loader import DocumentIngestion
from ingestion.document_cleaner import DocumentCleaner
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.index_manager import IndexManager

from chunking.parent_child_chunker import ParentChildChunker

from embedding.embedding_model import EmbeddingModel

from vectorstore.chroma_store import ChromaVectorStore
from vectorstore.parent_store import SQLiteParentStore

from retrieval.retriever import DocumentRetriever
from retrieval.bm25_retriever import BM25DocumentRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.parent_child_retriever import ParentChildRetriever
from retrieval.reranker import CrossEncoderReranker
from retrieval.query_decomposer import QueryDecomposer

from generation.contextual_compressor import ContextualCompressor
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

    chunker = ParentChildChunker(
        parent_chunk_size=2000,
        parent_chunk_overlap=200,
        child_chunk_size=400,
        child_chunk_overlap=50,
    )

    parent_store = SQLiteParentStore(database_path="data/parent_store_v2.db")

    embedding_service = EmbeddingModel()

    vector_db = ChromaVectorStore(
        embedding_model=embedding_service.model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence_v2",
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
    # 4. INCREMENTAL PARENT-CHILD INDEXING
    # ==========================================

    indexed_count = 0
    skipped_count = 0
    failed_count = 0

    for document_id, file_documents in documents_by_id.items():

        content_hash = file_documents[0].metadata["content_hash"]

        # Skip only when the manifest and parent storage
        # both contain the current document.
        if index_manager.is_document_indexed(
            document_id=document_id,
            content_hash=content_hash,
        ) and parent_store.has_document(document_id):

            print(
                f"Skipping unchanged document: "
                f"{file_documents[0].metadata['file_name']}"
            )

            skipped_count += 1
            continue

        print(f"\nProcessing: " f"{file_documents[0].metadata['file_name']}")

        try:

            # Capture existing child IDs before replacement.
            old_chunk_ids = vector_db.get_document_chunk_ids(document_id)

            # Generate parent and child chunks.
            parent_documents, child_documents = chunker.split_documents(file_documents)

            if not parent_documents or not child_documents:
                raise RuntimeError(f"Parent-child chunking failed: {document_id}")

            # Validate parent metadata.
            for parent in parent_documents:

                if parent.metadata.get("document_id") != document_id:
                    raise ValueError("Parent document_id mismatch.")

                if parent.metadata.get("content_hash") != content_hash:
                    raise ValueError("Parent content_hash mismatch.")

                if not parent.metadata.get("parent_id"):
                    raise ValueError("Parent is missing parent_id.")

            # Validate child metadata.
            for child in child_documents:

                if child.metadata.get("document_id") != document_id:
                    raise ValueError("Child document_id mismatch.")

                if child.metadata.get("content_hash") != content_hash:
                    raise ValueError("Child content_hash mismatch.")

                if not child.metadata.get("parent_id"):
                    raise ValueError("Child is missing parent_id.")

                if not child.metadata.get("child_id"):
                    raise ValueError("Child is missing child_id.")

            # Insert new child chunks into ChromaDB.
            new_chunk_ids = vector_db.add_documents(child_documents)

            if not new_chunk_ids:
                raise RuntimeError(f"Child vector insertion failed: {document_id}")

            # Persist parent chunks in SQLite.
            parent_store.add_documents(parent_documents)

            # Remove old child chunks after successful insertion.
            new_chunk_id_set = set(new_chunk_ids)

            old_ids_to_delete = [
                chunk_id
                for chunk_id in old_chunk_ids
                if chunk_id not in new_chunk_id_set
            ]

            vector_db.delete_documents(old_ids_to_delete)

            # Remove outdated parent records.
            new_parent_ids = [
                parent.metadata["parent_id"] for parent in parent_documents
            ]

            parent_store.delete_document(
                document_id=document_id,
                except_ids=new_parent_ids,
            )

            # Update manifest last.
            index_manager.update_document(
                document_id=document_id,
                content_hash=content_hash,
            )

            indexed_count += 1

            print(
                f"Indexed {len(parent_documents)} parent chunks "
                f"and {len(child_documents)} child chunks."
            )

        except Exception as error:

            failed_count += 1

            print(f"Failed to index {document_id}: {error}")

            # Keep the old manifest so the document is retried
            # on the next application startup.
            continue

    # ==========================================
    # 5. DETECT DELETED DOCUMENTS
    # ==========================================

    current_document_ids = set(documents_by_id.keys())

    indexed_document_ids = index_manager.get_all_document_ids()

    deleted_document_ids = indexed_document_ids - current_document_ids

    cleanup_enabled = (
        os.getenv(
            "ENABLE_DELETED_DOCUMENT_CLEANUP",
            "false",
        ).lower()
        == "true"
    )

    if cleanup_enabled and failed_count == 0:

        print(
            "\nDeleted documents detected:",
            len(deleted_document_ids),
        )

        for document_id in deleted_document_ids:

            deleted_chunks = vector_db.delete_document(document_id)

            deleted_parents = parent_store.delete_document(document_id)

            index_manager.remove_document(document_id)

            print(
                f"Removed {document_id}: "
                f"{deleted_chunks} child chunks and "
                f"{deleted_parents} parent chunks."
            )

    else:

        print(
            "\nAutomatic deleted-document cleanup disabled "
            "or skipped because indexing failed."
        )

    # ==========================================
    # 6. INDEXING SUMMARY
    # ==========================================

    print("\n========== INDEXING SUMMARY ==========")

    print("New/modified files indexed:", indexed_count)
    print("Unchanged files skipped:", skipped_count)
    print("Failed files:", failed_count)
    print("Deleted files detected:", len(deleted_document_ids))

    # ==========================================
    # 7. LOAD COMPLETE CHILD CORPUS
    # ==========================================

    all_chunks = vector_db.get_all_documents()

    print("\n========== VECTOR DATABASE ==========")

    print("Total child chunks:", len(all_chunks))
    print("Total parent chunks:", parent_store.count())

    if not all_chunks:

        print("No indexed documents available for retrieval.")
        return

    # ==========================================
    # 8. BM25 RETRIEVER
    # ==========================================

    bm25_retriever = BM25DocumentRetriever(
        documents=all_chunks,
        k=4,
    )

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
    # 11. PARENT-CHILD RETRIEVER
    # ==========================================

    parent_child_retriever = ParentChildRetriever(
        hybrid_retriever=hybrid_retriever,
        parent_store=parent_store,
    )

    print("\n========== METADATA FILTER TEST ==========")

    test_filter = {"file_name": {"$eq": "machine_learning_notes.txt"}}

    filtered_results = parent_child_retriever.retrieve(
        query="What is supervised learning?",
        k=4,
        metadata_filter=test_filter,
    )

    print(f"Filtered parent results: {len(filtered_results)}")

    for index, result in enumerate(filtered_results, start=1):
        document = result["document"]

        print(f"\nResult {index}")
        print("File:", document.metadata.get("file_name"))
        print("Parent ID:", document.metadata.get("parent_id"))
        print("Content:", document.page_content[:250])

        assert (
            document.metadata.get("file_name") == "machine_learning_notes.txt"
        ), "Metadata filter returned an unrelated document!"

    print("\nMetadata filter test completed.")

    # ==========================================
    # 12. QUERY DECOMPOSITION
    # ==========================================

    query_decomposer = QueryDecomposer(
        model_name=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini",
        ),
        max_subqueries=3,
    )

    # ==========================================
    # 13. CONTEXTUAL COMPRESSION
    # ==========================================

    contextual_compressor = ContextualCompressor(
        model_name=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini",
        ),
    )

    # ==========================================
    # 14. CROSS-ENCODER RERANKER
    # ==========================================

    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )

    # ==========================================
    # 15. RAG GENERATOR
    # ==========================================

    rag_generator = RAGGenerator(
        model_name=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini",
        ),
        temperature=0,
    )

    # ==========================================
    # 16. CONVERSATIONAL RAG
    # ==========================================

    chat_history = []

    print("\n========================================")
    print("Document Intelligence Assistant is ready!")
    print("Advanced RAG: Parent-Child + Hybrid Search")
    print("             + Query Decomposition")
    print("             + Contextual Compression")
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

            # ==================================
            # 1. REWRITE FOLLOW-UP QUESTION
            # ==================================

            standalone_query = rag_generator.rewrite_question(
                question=query,
                chat_history=chat_history,
            )

            print(f"\nRewritten query: {standalone_query}")

            # ==================================
            # 2. QUERY DECOMPOSITION
            # ==================================

            subqueries = query_decomposer.decompose(standalone_query)

            print("\nRetrieval queries:")

            for subquery in subqueries:
                print("-", subquery)

            # ==================================
            # 3. PARENT-CHILD RETRIEVAL
            # ==================================

            combined_results = {}

            for subquery in subqueries:

                # 1. Retrieve child chunks directly
                child_results = hybrid_retriever.retrieve(
                    query=subquery,
                    k=12,
                    metadata_filter=None,
                )

                print(f"\nSubquery: {subquery}")
                print("Child chunks retrieved:", len(child_results))

                # 2. Inspect child metadata and parent IDs
                for index, item in enumerate(child_results, start=1):
                    child = item["document"]
                    parent_id = child.metadata.get("parent_id")

                    print(f"\nChild {index}")
                    print("File:", child.metadata.get("file_name"))
                    print("Child ID:", child.metadata.get("child_id"))
                    print("Parent ID:", parent_id)
                    print("RRF score:", item["rrf_score"])
                    print("Content:", child.page_content[:200])

                    if parent_id:
                        parent = parent_store.get(parent_id)
                        print("Parent exists in SQLite:", parent is not None)
                    else:
                        print("Parent ID is missing!")

                # 3. Run normal parent-child retrieval
                results = parent_child_retriever.retrieve(
                    query=subquery,
                    k=4,
                    metadata_filter=None,
                )

                print("\nFinal parent results:", len(results))

                for index, result in enumerate(results, start=1):

                    doc = result["document"]

                    print(f"\nParent {index}")
                    print("File:", doc.metadata.get("file_name"))
                    print("Parent ID:", doc.metadata.get("parent_id"))
                    print("RRF Score:", result["rrf_score"])
                    print("Content length:", len(doc.page_content))
                    print("Preview:", doc.page_content[:300])

                for result in results:

                    document = result["document"]
                    parent_id = document.metadata.get("parent_id")

                    if not parent_id:
                        continue

                    if (
                        parent_id not in combined_results
                        or result["rrf_score"]
                        > combined_results[parent_id]["rrf_score"]
                    ):
                        combined_results[parent_id] = result

            retrieved_results = sorted(
                combined_results.values(),
                key=lambda item: item["rrf_score"],
                reverse=True,
            )[:8]

            print(
                "Retrieved parent chunks:",
                len(retrieved_results),
            )

            if not retrieved_results:

                print("\nNo relevant documents were retrieved.")

                continue

            # ==================================
            # 4. CROSS-ENCODER RERANKING
            # ==================================

            reranked_results = reranker.rerank(
                query=standalone_query,
                retrieved_results=retrieved_results,
                top_n=4,
            )

            # ==================================
            # 5. CONTEXTUAL COMPRESSION
            # ==================================

            compressed_results = contextual_compressor.compress(
                query=standalone_query,
                retrieved_results=reranked_results,
            )

            print("\n========== COMPRESSION DIAGNOSTICS ==========")

            for index, result in enumerate(compressed_results, start=1):
                original = result["document"]
                content = original.page_content

                print(f"\nCompressed result {index}")
                print("Parent ID:", original.metadata.get("parent_id"))
                print("Compressed characters:", len(content))
                print("Compressed content:")
                print(content)

            print(
                "Chunks after compression:",
                len(compressed_results),
            )

            # ==================================
            # 6. ANSWER GENERATION
            # ==================================

            # If compression removes every result, use the
            # reranked parent documents as a safe fallback.
            final_results = (
                compressed_results if compressed_results else reranked_results
            )

            result = rag_generator.generate_answer(
                query=standalone_query,
                reranked_results=final_results,
            )

            # ==================================
            # DEBUG INFORMATION
            # ==================================

            print("\n========== DEBUG INFORMATION ==========")

            print("\nDraft answer:")
            print(result.get("draft_answer"))

            print("\nCitation validation:")
            print(result.get("citation_validation"))

            print("\nAnswer verification:")
            print(result.get("answer_verification"))

            print("\nRetrieved context:")

            for source in result.get("sources", []):
                print("\nSource:", source["source"])
                print("File:", source["file_name"])
                print("Characters:", len(source["content"]))
                print("Content:")
                print(source["content"])

            # ==================================
            # DISPLAY FINAL ANSWER
            # ==================================

            print(f"\nAssistant: {result['answer']}")

            # ==================================
            # DISPLAY SOURCES
            # ==================================

            if result["sources"]:
                print("\nSources:")

                for source in result["sources"]:
                    print(
                        f"- {source['source']} | "
                        f"{source['file_name']} | "
                        f"Page: {source['page']}"
                    )

            # ==================================
            # SAVE CONVERSATION
            # ==================================

            chat_history.append(
                {
                    "role": "user",
                    "content": query,
                }
            )

            chat_history.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                }
            )

        except Exception as error:

            print(f"\nAn error occurred: {error}")

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
