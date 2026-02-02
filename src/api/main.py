from fastapi import FastAPI
from src.api.routes import router
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

app = FastAPI(title="Medical RAG API")

app.include_router(router)


# ==============================
# Prometheus endpoint
# ==============================
@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
    