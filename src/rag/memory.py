from collections import deque


class ConversationMemory:
    """
    Lightweight in-memory chat history.

    Keeps last N turns only (sliding window).
    Good enough for most RAG apps.
    """

    def __init__(self, max_turns: int = 3):
        self.history = deque(maxlen=max_turns)

    # ---------------------------------
    # API
    # ---------------------------------
    def add(self, question: str, answer: str):
        self.history.append((question, answer))

    def get_history(self) -> str:
        if not self.history:
            return ""

        lines = []
        for q, a in self.history:
            lines.append(f"User: {q}")
            lines.append(f"Assistant: {a}")

        return "\n".join(lines)
