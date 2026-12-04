class HybridRetriever:

    def __init__(self, vector_retriever, bm25_retriever, rrf_constant=60):

        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_constant = rrf_constant

    @staticmethod
    def _document_key(document):

        return (
            document.metadata.get("document_id"),
            document.metadata.get("parent_id"),
            document.metadata.get("child_id"),
            document.metadata.get("start_index"),
            document.page_content,
        )

    def retrieve(self, query, k=4, metadata_filter=None):

        vector_results = self.vector_retriever.similarity_search(
            query=query,
            k=k,
            metadata_filter=metadata_filter,
        )

        bm25_results = self.bm25_retriever.search(
            query,
            metadata_filter=metadata_filter,
        )

        scores = {}
        documents = {}

        for result_list in [vector_results, bm25_results]:

            seen_in_list = set()

            for rank, document in enumerate(result_list, start=1):

                key = self._document_key(document)

                if key in seen_in_list:
                    continue

                seen_in_list.add(key)
                documents[key] = document

                scores[key] = scores.get(key, 0) + 1 / (self.rrf_constant + rank)

        ranked_results = sorted(
            documents.items(),
            key=lambda item: scores[item[0]],
            reverse=True,
        )

        return [
            {
                "document": document,
                "rrf_score": scores[key],
            }
            for key, document in ranked_results[:k]
        ]
