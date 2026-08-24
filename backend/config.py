import os
from pathlib import Path
from typing import List

# Automatically load .env file if present
env_file_path = Path(__file__).resolve().parent / ".env"
if env_file_path.exists():
    with open(env_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()

try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseModel as BaseSettings  # type: ignore

class Settings(BaseSettings):
    PROJECT_NAME: str = "SatQuery AI API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # CORS Origins (allow frontend dev servers)
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:3002",
        "http://127.0.0.1:3002",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    
    # Storage scratchpads & paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOADS_DIR: Path = DATA_DIR / "uploads"
    TILES_DIR: Path = DATA_DIR / "tiles"
    CACHE_DIR: Path = DATA_DIR / "cache"
    SAMPLES_DIR: Path = DATA_DIR / "samples"
    
    # Multimodal Engine & Keys
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    INFERENCE_BACKEND: str = os.getenv("INFERENCE_BACKEND", "gemini")
    QWEN_MODEL_PATH: str = os.getenv("QWEN_MODEL_PATH", "Qwen/Qwen2-VL-7B-Instruct")
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    class Config:
        case_sensitive = False
        extra = "allow"
        env_file = ".env"

settings = Settings()

# Ensure required directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
settings.TILES_DIR.mkdir(parents=True, exist_ok=True)
settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
settings.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
