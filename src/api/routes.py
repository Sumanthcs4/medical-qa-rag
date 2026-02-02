from fastapi import APIRouter
from src.models.request import QueryRequest
from src.models.response import QueryResponse
from src.services.query_service import query_service

router = APIRouter()


@router.post("/ask", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    result = query_service.ask(req.question)
    return result
