import pickle
import faiss
import numpy as np

from src.utils.logger import setup_logger
from src.config.settings import FAISS_INDEX_PATH, TEXT_CHUNKS_PATH

logger = setup_logger()


class FAISSIndexBuilder:

    def build_and_save(self, embeddings: np.ndarray, metadata: list):

        if len(embeddings) == 0:
            logger.warning("No embeddings provided. Skipping index build.")
            return

        dim = embeddings.shape[1]

        logger.info(f"Building FAISS index with dim={dim}")

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype("float32"))

        logger.info(f"Indexed {index.ntotal} vectors")

        faiss.write_index(index, FAISS_INDEX_PATH)

        with open(TEXT_CHUNKS_PATH, "wb") as f:
            pickle.dump(metadata, f)

        logger.info(f"Index saved → {FAISS_INDEX_PATH}")
        logger.info(f"Metadata saved → {TEXT_CHUNKS_PATH}")
