from src.rag.loader import VectorStoreLoader
from src.rag.chain import RAGChain
from src.rag.memory import ConversationMemory
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever


def main():

    print("Loading vector store...")
    loader = VectorStoreLoader()

    # ✅ load first
    index, metadata = loader.load()

    # ✅ then create retriever
    print("Initializing retriever...")
    retriever = HybridRetriever(index, metadata, k=4)

    print("Initializing memory + reranker...")
    memory = ConversationMemory()
    reranker = CrossEncoderReranker()

    print("Loading chain (LLM loads once)...")
    rag = RAGChain(
        retriever=retriever,
        memory=memory,
        reranker=reranker
    )

    print("\nSystem ready ✅\n")

    while True:
        q = input("Ask (or exit): ")

        if q.lower() == "exit":
            break

        res = rag.ask(q)

        print("\nAnswer:\n", res["answer"])
        print("\nConfidence:", res.get("confidence"))
        print("\nSources:", res["sources"])
        print("-" * 60)


if __name__ == "__main__":
    main()
