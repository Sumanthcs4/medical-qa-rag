from typing import List
from langchain_core.documents import Document


class RAGChunkProcessor:
    """
    Light runtime cleaning of retrieved chunks.

    Does NOT split documents.
    Only:
    - trims
    - filters small noise
    - limits length
    """

    def __init__(self, min_chars: int = 50, max_chars: int = 1500):
        self.min_chars = min_chars
        self.max_chars = max_chars

    def process(self, docs: List[Document]) -> List[Document]:

        cleaned = []

        for d in docs:
            text = d.page_content.strip()

            if len(text) < self.min_chars:
                continue

            text = text[: self.max_chars]

            cleaned.append(
                Document(
                    page_content=text,
                    metadata=d.metadata
                )
            )

        return cleaned
