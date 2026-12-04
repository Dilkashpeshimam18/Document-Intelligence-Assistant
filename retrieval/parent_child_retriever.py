class ParentChildRetriever:

    def __init__(self, hybrid_retriever, parent_store):

        self.hybrid_retriever = hybrid_retriever
        self.parent_store = parent_store

    def retrieve(
        self,
        query,
        k=4,
        metadata_filter=None,
    ):

        child_results = self.hybrid_retriever.retrieve(
            query=query,
            k=k * 3,
            metadata_filter=metadata_filter,
        )

        parent_scores = {}

        for result in child_results:

            child = result["document"]

            parent_id = child.metadata.get("parent_id")

            if not parent_id:
                continue

            score = result["rrf_score"]

            if parent_id not in parent_scores or score > parent_scores[parent_id]:
                parent_scores[parent_id] = score

        if not parent_scores:
            return []

        parent_ids = sorted(
            parent_scores,
            key=lambda parent_id: parent_scores[parent_id],
            reverse=True,
        )

        parents = self.parent_store.get_many(parent_ids)

        results = []

        for parent in parents:

            parent_id = parent.metadata.get("parent_id")

            if not parent_id:
                continue

            results.append(
                {
                    "document": parent,
                    "rrf_score": parent_scores[parent_id],
                }
            )

        return results[:k]
