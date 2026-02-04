from src.rag.chain import RAGChain
from src.rag.loader import VectorStoreLoader
from src.rag.memory import ConversationMemory
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever
from src.utils.logger import setup_logger
from src.cache.query_cache import QueryCache

# metrics
from src.monitoring.metrics import (
    REQUEST_COUNT,
    CACHE_HIT_COUNT,
    STREAM_REQUEST_COUNT,
    Timer
)

logger = setup_logger()


class QueryService:
    """
    Production Query Service

    Responsibilities:
        → Hybrid retrieval (FAISS + BM25)
        → Reranking
        → Redis cache
        → Streaming
        → Metrics tracking

    Cache strategy:
        ask()     → cached
        stream()  → NOT cached
    """

    def __init__(self):
        logger.info("🔄 Initializing QueryService (loading FAISS + models)...")

        # ---------------------------
        # Load vector store ONCE
        # ---------------------------
        loader = VectorStoreLoader()
        index, metadata = loader.load()

        retriever = HybridRetriever(index, metadata)
        memory = ConversationMemory()
        reranker = CrossEncoderReranker()

        self.rag = RAGChain(
            retriever=retriever,
            memory=memory,
            reranker=reranker
        )

        self.cache = QueryCache()

        logger.info("✅ QueryService ready")

    # =================================================
    # NORMAL ASK (CACHED + METRICS)
    # =================================================
    def ask(self, question: str):
        logger.info(f"Incoming query: {question}")
        REQUEST_COUNT.inc()

        with Timer():

            cached = self.cache.get(question)

            if cached:
                CACHE_HIT_COUNT.inc()
                logger.info("Cache hit")
                return cached

            logger.info("Cache miss → running RAG")

            result = self.rag.ask(question)

            self.cache.set(question, result)

            return result

    # =================================================
    # STREAMING (NO CACHE + METRICS)
    # =================================================
    def stream(self, question: str):
        logger.info(f"Streaming query: {question}")
        STREAM_REQUEST_COUNT.inc()

        return self.rag.stream(question)


# =====================================================
# GLOBAL INSTANCE (lazy init)
# =====================================================
query_service: QueryService | None = None


def init_query_service():
    """
    Called once during FastAPI startup.
    Loads all heavy models AFTER server starts.
    """
    global query_service

    if query_service is None:
        query_service = QueryService()


def get_query_service() -> QueryService:
    """
    Safe accessor used by routes.
    """
    if query_service is None:
        raise RuntimeError("QueryService not initialized yet")

    return query_service
