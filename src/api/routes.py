from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.models.request import QueryRequest
from src.models.response import QueryResponse
from src.services.query_service import get_query_service

router = APIRouter()


# ===============================
# NORMAL
# ===============================
@router.post("/ask", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    return query_service.ask(req.question)


# ===============================
# SAFE streaming wrapper
# ===============================
def safe_stream(gen):
    try:
        for chunk in gen:
            yield chunk
    except Exception:
        # swallow HF streamer timeout (_queue.Empty)
        return


# ===============================
# streaming endpoint
# ===============================
@router.post("/stream")
def stream_answer(req: QueryRequest):

    return StreamingResponse(
        safe_stream(query_service.stream(req.question)),
        media_type="text/plain"
    )
