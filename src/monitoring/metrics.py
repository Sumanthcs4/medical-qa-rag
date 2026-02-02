import time
from prometheus_client import Counter, Histogram

# =========================================
# Counters
# =========================================

REQUEST_COUNT = Counter(
    "rag_requests_total",
    "Total RAG requests"
)

CACHE_HIT_COUNT = Counter(
    "rag_cache_hits_total",
    "Total cache hits"
)

STREAM_REQUEST_COUNT = Counter(
    "rag_stream_requests_total",
    "Total streaming requests"
)

# =========================================
# Latency histogram
# =========================================

REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "Time spent generating answers"
)


# =========================================
# Simple timer helper
# =========================================

class Timer:
    def __enter__(self):
        self.start = time.time()

    def __exit__(self, *args):
        REQUEST_LATENCY.observe(time.time() - self.start)
