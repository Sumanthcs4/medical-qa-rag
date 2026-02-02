from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.models.request import QueryRequest
from src.models.response import QueryResponse
from src.services.query_service import query_service

router = APIRouter()


# ===============================
# NORMAL 
# ===============================
@router.post("/ask", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    result = query_service.ask(req.question)
    return result


# ===============================
# streaming endpoint
# ===============================
@router.post("/stream")
def stream_answer(req: QueryRequest):

    return StreamingResponse(
        query_service.stream(req.question),
        media_type="text/plain"
    )
