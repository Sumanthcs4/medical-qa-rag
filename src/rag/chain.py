from langsmith import traceable

from src.core.llm_handler import get_llm
from .prompts import QA_PROMPT
from .chunker import RAGChunkProcessor
from .evaluator import RAGEvaluator


class RAGChain:
    """
    Main RAG

    Flow:
        retrieve
        → chunk clean
        → rerank
        → memory
        → LLM
        → evaluate
    """

    def __init__(self, retriever, reranker=None, memory=None):
        self.retriever = retriever
        self.reranker = reranker
        self.memory = memory

        self.chunker = RAGChunkProcessor()
        self.evaluator = RAGEvaluator()

        self.llm = get_llm()

    # ------------------------------------------------
    # utils
    # ------------------------------------------------
    def _format_docs(self, docs):
        return "\n\n".join(d.page_content for d in docs)

    # ------------------------------------------------
    # main
    # ------------------------------------------------
    @traceable(name="rag_chain")
    def ask(self, question: str):

        # ============================================
        # 1️⃣ retrieve (hybrid)
        # ============================================
        docs = self.retriever.retrieve(question)

        # ============================================
        # 2️⃣ clean chunks (remove noise)
        # ============================================
        docs = self.chunker.process(docs)

        # ============================================
        # 3️⃣ rerank (optional)
        # ============================================
        if self.reranker:
            docs = self.reranker.rerank(question, docs)

        # ============================================
        # 4️⃣ build context
        # ============================================
        context = self._format_docs(docs)

        history = ""
        if self.memory:
            history = self.memory.get_history()

        prompt = QA_PROMPT.format(
            context=context,
            question=question,
            history=history
        )

        # ============================================
        # 5️⃣ generate answer
        # ============================================
        answer = self.llm.invoke(prompt)
        answer = answer.split("Answer:")[-1].strip()


        # ============================================
        # 6️⃣ evaluate answer
        # ============================================
        eval_result = self.evaluator.evaluate(answer, docs)

        # ============================================
        # 7️⃣ update memory
        # ============================================
        if self.memory:
            self.memory.add(question, answer)

        # ============================================
        # 8️⃣ return structured response
        # ============================================
        return {
            "answer": answer.strip(),
            "confidence": eval_result["confidence"],
            "sources": eval_result["sources"]
        }
    # ------------------------------------------------
    # streaming version 
    # ------------------------------------------------
    def stream(self, question: str):
        docs = self.retriever.retrieve(question)
        docs = self.chunker.process(docs)

        if self.reranker:
            docs = self.reranker.rerank(question, docs)

        context = self._format_docs(docs)

        history = ""
        if self.memory:
            history = self.memory.get_history()

        prompt = QA_PROMPT.format(
            context=context,
            question=question,
            history=history
        )

        answer_parts = []
        started = False

        for chunk in self.llm.stream(prompt):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)

            answer_parts.append(token)
            text = "".join(answer_parts)

            if not started:
                if "Answer:" in text:
                    started = True
                    yield text.split("Answer:")[-1]
            else:
                yield token

        final_answer = "".join(answer_parts).split("Answer:")[-1].strip()

        eval_result = self.evaluator.evaluate(final_answer, docs)

        if self.memory:
            self.memory.add(question, final_answer)
