import pickle
import faiss

from src.utils.logger import setup_logger
from src.config.settings import FAISS_INDEX_PATH, TEXT_CHUNKS_PATH

logger = setup_logger()

class VectorStoreLoader:
    """
    Responsibility:
        Load FAISS index + metadata from disk

    Used during app startup.
    """

    def __init__(self):
        self.index = None
        self.metadata = None

    def load(self):
        logger.info("Loading FAISS index and metadata...")

        # load FAISS index
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        logger.info(f"FAISS index loaded | vectors: {self.index.ntotal}")

        # load metadata
        with open(TEXT_CHUNKS_PATH, "rb") as f:
            self.metadata = pickle.load(f)

        logger.info(f"Metadata loaded | chunks: {len(self.metadata)}")

        return self.index, self.metadata