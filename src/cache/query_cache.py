import json
from .redis_client import redis_client

TTL_SECONDS = 60 * 60 * 24  # 24 hours


class QueryCache:

    def get(self, question: str):
        key = self._key(question)

        data = redis_client.get(key)
        if not data:
            return None

        return json.loads(data)

    def set(self, question: str, result: dict):
        key = self._key(question)

        redis_client.setex(
            key,
            TTL_SECONDS,
            json.dumps(result)
        )

    def _key(self, q: str):
        return f"rag:{q.strip().lower()}"
