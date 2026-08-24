from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from .config import settings
from .api.v1.router import api_router
from .models.schemas import HealthResponse

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="SatQuery AI - Geospatial Satellite Imagery Analysis API",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Top-level Health Check Endpoint (GET /health)
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def root_health_check():
    """Top-level health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy",
        project=settings.PROJECT_NAME,
        version=settings.VERSION,
    )

# Include Modular API v1 Router
app.include_router(api_router, prefix=settings.API_V1_STR)

# Mount local scratchpad tiles & cache directories if exists
if settings.TILES_DIR.exists():
    app.mount("/tiles", StaticFiles(directory=str(settings.TILES_DIR)), name="tiles")

if settings.CACHE_DIR.exists():
    app.mount("/cache", StaticFiles(directory=str(settings.CACHE_DIR)), name="cache")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
