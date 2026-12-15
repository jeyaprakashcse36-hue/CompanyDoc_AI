from fastapi import FastAPI

from app.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description="Enterprise Document Intelligence and RAG API",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Enterprise RAG Assistant",
        "status": "running"
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "environment": settings.APP_ENV
    }