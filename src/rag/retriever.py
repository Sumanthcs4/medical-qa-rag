import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.utils.logger import setup_logger
from src.config.settings import EMBEDDING_MODEL_NAME

logger = setup_logger()


class HybridRetriever:
    """
    Production Hybrid Retriever

    Uses:
    - FAISS (semantic similarity)
    - BM25 (keyword search)

    Works with:
    - prebuilt FAISS index from disk
    - existing metadata

    Does NOT rebuild index at runtime
    """

    def __init__(self, index, metadata, k: int = 4):
        logger.info("Initializing Hybrid Retriever (FAISS + BM25)")

        self.index = index
        self.metadata = metadata
        self.k = k

        # -------------------------
        # query embedding model
        # -------------------------
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # -------------------------
        # BM25 setup
        # -------------------------
        self.texts = [m["text"] for m in metadata]
        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    # ------------------------------------------------
    # FAISS (semantic)
    # ------------------------------------------------
    def _faiss_search(self, query):
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True
        ).astype("float32")

        scores, ids = self.index.search(query_vec, self.k * 2)

        return ids[0]

    # ------------------------------------------------
    # BM25 (keyword)
    # ------------------------------------------------
    def _bm25_search(self, query):
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)

        top_idx = np.argsort(scores)[::-1][: self.k * 2]

        return top_idx

    # ------------------------------------------------
    # Public API
    # ------------------------------------------------
    def retrieve(self, query: str):

        logger.info(f"Hybrid retrieving for query: {query}")

        dense_ids = self._faiss_search(query)
        sparse_ids = self._bm25_search(query)

        combined_ids = list(dict.fromkeys(list(dense_ids) + list(sparse_ids)))

        docs = []

        for idx in combined_ids[: self.k]:
            m = self.metadata[idx]

            docs.append(
                Document(
                    page_content=m["text"],
                    metadata={"source": m["source"]}
                )
            )

        logger.info(f"Retrieved {len(docs)} hybrid chunks")

        return docs
