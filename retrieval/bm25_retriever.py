from langchain_community.retrievers import BM25Retriever


class BM25DocumentRetriever:

    def __init__(self, documents, k=4):

        if not documents:
            raise ValueError("Documents cannot be empty")

        self.documents = documents
        self.k = k

        self.retriever = BM25Retriever.from_documents(
            documents,
            k=k,
        )

    @staticmethod
    def _matches_filter(metadata, metadata_filter):

        if not metadata_filter:
            return True

        for key, expected in metadata_filter.items():

            actual = metadata.get(key)

            if isinstance(expected, dict):

                if "$eq" in expected and actual != expected["$eq"]:
                    return False

                if "$in" in expected and actual not in expected["$in"]:
                    return False

            elif actual != expected:
                return False

        return True

    def search(self, query, metadata_filter=None):

        # No filter: use the existing BM25 retriever.
        if not metadata_filter:
            return self.retriever.invoke(query)

        # Filter the complete corpus before BM25 ranking.
        filtered_documents = [
            document
            for document in self.documents
            if self._matches_filter(
                document.metadata,
                metadata_filter,
            )
        ]

        if not filtered_documents:
            return []

        # Build a temporary BM25 retriever from matching documents only.
        filtered_retriever = BM25Retriever.from_documents(
            filtered_documents,
            k=min(self.k, len(filtered_documents)),
        )

        return filtered_retriever.invoke(query)
