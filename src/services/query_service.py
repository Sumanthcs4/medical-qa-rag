from src.rag.chain import RAGChain
from src.rag.loader import VectorStoreLoader
from src.rag.memory import ConversationMemory
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever


class QueryService:

    def __init__(self):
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

    def ask(self, question: str):
        return self.rag.ask(question)


#  single global instance (important)
query_service = QueryService()
