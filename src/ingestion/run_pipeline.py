from src.utils.logger import setup_logger
from src.config.settings import RAW_DATA_DIR

from src.ingestion.process import PDFProcessor
from src.ingestion.chunk import TextChunker
from src.ingestion.embed import EmbeddingGenerator
from src.ingestion.build_index import FAISSIndexBuilder

logger = setup_logger()


def run():
    logger.info("========== Starting Ingestion Pipeline ==========")

    # 1. load PDFs
    processor = PDFProcessor(RAW_DATA_DIR)
    docs = processor.load_pdfs()

    # 2. chunk
    chunker = TextChunker()
    chunks = chunker.chunk_documents(docs)

    # 3. embed
    embedder = EmbeddingGenerator()
    embeddings, metadata = embedder.embed_chunks(chunks)

    # 4. build FAISS
    builder = FAISSIndexBuilder()
    builder.build_and_save(embeddings, metadata)

    logger.info("========== Ingestion Completed Successfully ==========")


if __name__ == "__main__":
    run()
