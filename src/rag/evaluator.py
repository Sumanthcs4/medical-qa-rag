from typing import List
from langchain_core.documents import Document


class RAGEvaluator:
    """
    Produces:
    - confidence score
    - sources
    """

    def evaluate(self, answer: str, docs: List[Document]):

        # simple heuristic
        answer_len = len(answer.strip())

        if answer_len < 20:
            confidence = 0.2
        elif answer_len < 80:
            confidence = 0.6
        else:
            confidence = 0.9

        sources = list({d.metadata.get("source") for d in docs})

        return {
            "confidence": confidence,
            "sources": sources
        }
