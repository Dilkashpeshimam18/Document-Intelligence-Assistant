from pathlib import Path
from hashlib import sha256

from langchain_chroma import Chroma
from langchain_core.documents import Document


class ChromaVectorStore:

    def __init__(
        self,
        embedding_model,
        persist_directory="./data/chroma_db",
        collection_name="document_intelligence",
    ):

        self.persist_directory = str(Path(persist_directory).resolve())

        Path(self.persist_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=self.persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
        )

    # ==========================================
    # GENERATE STABLE CHUNK IDS
    # ==========================================

    def _generate_ids(self, documents):

        ids = []

        for document in documents:

            identity = (
                str(document.metadata.get("document_id", ""))
                + str(document.metadata.get("content_hash", ""))
                + str(document.metadata.get("parent_id", ""))
                + str(document.metadata.get("child_id", ""))
                + str(document.metadata.get("start_index", ""))
                + document.page_content
            )

            chunk_id = sha256(identity.encode("utf-8")).hexdigest()

            ids.append(chunk_id)

        return ids

    # ==========================================
    # ADD DOCUMENTS
    # ==========================================

    def add_documents(self, documents):

        if not documents:
            return []

        ids = self._generate_ids(documents)

        self.vector_store.add_documents(
            documents=documents,
            ids=ids,
        )

        return ids

    # ==========================================
    # SIMILARITY SEARCH
    # ==========================================

    def similarity_search(
        self,
        query,
        k=4,
        metadata_filter=None,
    ):

        return self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=metadata_filter,
        )

    # ==========================================
    # SIMILARITY SEARCH WITH SCORE
    # ==========================================

    def similarity_search_with_score(
        self,
        query,
        k=4,
        metadata_filter=None,
    ):

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=metadata_filter,
        )

    # ==========================================
    # GET CHUNK IDS FOR A DOCUMENT
    # ==========================================

    def get_document_chunk_ids(self, document_id):

        if not document_id:
            return []

        result = self.vector_store.get(where={"document_id": document_id})

        return result.get("ids", [])

    # ==========================================
    # DELETE SELECTED CHUNKS
    # ==========================================

    def delete_documents(self, ids):

        if ids:

            self.vector_store.delete(ids=ids)

    # ==========================================
    # DELETE ALL CHUNKS FOR A DOCUMENT
    # ==========================================

    def delete_document(self, document_id):

        ids = self.get_document_chunk_ids(document_id)

        self.delete_documents(ids)

        return len(ids)

    # ==========================================
    # GET ALL STORED DOCUMENTS
    # ==========================================

    def get_all_documents(self):

        result = self.vector_store.get(include=["documents", "metadatas"])

        documents = []

        for content, metadata in zip(
            result.get("documents", []),
            result.get("metadatas", []),
        ):

            if content is None:
                continue

            documents.append(
                Document(
                    page_content=content,
                    metadata=metadata or {},
                )
            )

        return documents
