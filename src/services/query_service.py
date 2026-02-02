from src.rag.chain import RAGChain
from src.rag.loader import VectorStoreLoader
from src.rag.memory import ConversationMemory
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever
from src.utils.logger import setup_logger
logger = setup_logger()
from src.cache.query_cache import QueryCache

# metrics
from src.monitoring.metrics import (
    REQUEST_COUNT,
    CACHE_HIT_COUNT,
    STREAM_REQUEST_COUNT,
    Timer
)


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

    # =================================================
    # NORMAL ASK (CACHED + METRICS)
    # =================================================
    def ask(self, question: str):
        """
        Flow:
            metrics++
            → check cache
            → if hit → return fast
            → else run RAG → cache → return
        """
        logger.info(f"Incoming query: {question}")
        REQUEST_COUNT.inc()

        with Timer():  # measure latency automatically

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
        """
        Streaming:
            - no cache
            - live tokens
            - tracked separately
        """
        logger.info(f"Streaming query: {question}")
        STREAM_REQUEST_COUNT.inc()

        return self.rag.stream(question)


# =====================================================
# SINGLE GLOBAL INSTANCE (important for performance)
# =====================================================
query_service = QueryService()
