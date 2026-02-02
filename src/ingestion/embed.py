import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.logger import setup_logger
from src.config.settings import EMBEDDING_MODEL_NAME, EMBED_BATCH_SIZE

logger = setup_logger()


class EmbeddingGenerator:
    """
    Responsibility:
        Convert text chunks → embedding vectors
        
    """

    def __init__(self):
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")

        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.batch_size = EMBED_BATCH_SIZE

    def embed_chunks(self, chunks: list[dict]):
        """
        chunks: [{"text": str, "source": str}]

        Returns:
            embeddings: np.ndarray (N, dim)
            metadata: list[dict]
        """

        if not chunks:
            logger.warning("No chunks provided for embedding")
            return np.array([]), []

        logger.info(f"Generating embeddings for {len(chunks)} chunks...")

        texts = [c["text"] for c in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True   # 🔥 important for cosine similarity
        )

        logger.info(f"Embeddings shape: {embeddings.shape}")

        metadata = [
            {
                "source": c["source"],
                "text": c["text"]
            }
            for c in chunks
        ]

        return embeddings, metadata
