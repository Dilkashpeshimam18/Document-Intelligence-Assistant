import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter


class ParentChildChunker:

    def __init__(
        self,
        parent_chunk_size=2000,
        parent_chunk_overlap=200,
        child_chunk_size=400,
        child_chunk_overlap=50,
    ):

        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,
        )

        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,
        )

    def split_documents(self, documents):

        parent_documents = []
        child_documents = []

        for document in documents:

            document_id = document.metadata.get("document_id")
            content_hash = document.metadata.get("content_hash")

            if not document_id or not content_hash:
                raise ValueError("Documents must contain document_id and content_hash.")

            # First create larger parent chunks.
            parents = self.parent_splitter.split_documents([document])

            for parent in parents:

                parent_start = parent.metadata.get("start_index", 0)

                # Generate a deterministic ID for each parent.
                parent_identity = (
                    f"{document_id}:{content_hash}:"
                    f"{parent.metadata.get('page', 0)}:"
                    f"{parent_start}:{parent.page_content}"
                )

                parent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, parent_identity))

                parent.metadata["parent_id"] = parent_id

                parent_documents.append(parent)

                # Split each parent into smaller searchable children.
                children = self.child_splitter.split_documents([parent])

                for child in children:

                    child_start = child.metadata.get("start_index", 0)

                    child_identity = f"{parent_id}:{child_start}:{child.page_content}"

                    child_id = str(uuid.uuid5(uuid.NAMESPACE_URL, child_identity))

                    child.metadata["parent_id"] = parent_id
                    child.metadata["child_id"] = child_id

                    child_documents.append(child)

        return parent_documents, child_documents
