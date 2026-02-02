from fastapi import FastAPI
from src.api.routes import router

app = FastAPI(title="Medical RAG API")

app.include_router(router)
