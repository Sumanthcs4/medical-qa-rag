from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Cross-encoder reranker.

    Improves precision by re-scoring retrieved chunks.
    """

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 4
    ):
        self.model = CrossEncoder(model_name)
        self.top_k = top_k

    def rerank(self, query, docs):
        if not docs:
            return docs

        pairs = [(query, d.page_content) for d in docs]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(docs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [d for d, _ in ranked[:self.top_k]]
