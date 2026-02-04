from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.routes import router
from src.services.query_service import init_query_service

app = FastAPI(title="Medical RAG API")


# ✅ load heavy models AFTER server starts
@app.on_event("startup")
def startup():
    init_query_service()


app.include_router(router)


# ✅ Auto metrics (creates /metrics automatically)
Instrumentator().instrument(app).expose(app)
