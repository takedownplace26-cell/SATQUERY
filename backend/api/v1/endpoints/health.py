from fastapi import APIRouter
from backend.config import settings
from backend.models.schemas import HealthResponse

router = APIRouter()

@router.get("", response_model=HealthResponse)
async def health_check():
    """Health check endpoint confirming API status and active inference engine."""
    return HealthResponse(
        status="healthy",
        project=settings.PROJECT_NAME,
        version=settings.VERSION,
        inference_backend=settings.INFERENCE_BACKEND,
    )
