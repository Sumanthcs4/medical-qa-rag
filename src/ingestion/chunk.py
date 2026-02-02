from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.logger import setup_logger

logger = setup_logger()

class TextChunker:
    def __init__(self, chunk_size=800, overlap=150):
        """
        Smaller chunks work better for embeddings.
        800–1000 chars is sweet spot for RAG.
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap
        )

    def chunk_documents(self, documents):
        logger.info("Starting chunking with LangChain splitter...")

        chunks = []

        for doc in documents:
            texts = self.splitter.split_text(doc["text"])

            for t in texts:
                chunks.append({
                    "text": t,
                    "source": doc["source"]
                })

        logger.info(f"Created {len(chunks)} chunks")

        return chunks
    