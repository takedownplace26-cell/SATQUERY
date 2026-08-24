from fastapi import APIRouter
from .endpoints import health, upload, query

api_router = APIRouter()

api_router.include_router(health.router, prefix="/health", tags=["Health"])
api_router.include_router(upload.router, prefix="/upload", tags=["Ingestion & Uploads"])
api_router.include_router(query.router, prefix="/query", tags=["Agentic Query & Reasoning"])
