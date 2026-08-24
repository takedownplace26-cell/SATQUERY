from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime

class HealthResponse(BaseModel):
    status: str = Field(..., example="healthy")
    project: str = Field(..., example="SatQuery AI API")
    version: str = Field(..., example="1.0.0")
    inference_backend: Optional[str] = Field(default="gemini", example="gemini")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class BoundingBox(BaseModel):
    min_lat: float = Field(..., description="Minimum latitude (South)")
    min_lon: float = Field(..., description="Minimum longitude (West)")
    max_lat: float = Field(..., description="Maximum latitude (North)")
    max_lon: float = Field(..., description="Maximum longitude (East)")

class QueryRequest(BaseModel):
    prompt: str = Field(..., description="Natural language query for satellite imagery analysis")
    bbox: Optional[BoundingBox] = None
    target_date: Optional[str] = None
    satellite_source: Optional[str] = "Sentinel-2"

class QueryResponse(BaseModel):
    query_id: str
    prompt: str
    analysis: str
    detected_features: List[Dict[str, Any]] = []
    tile_url: Optional[str] = None
    metadata: Dict[str, Any] = {}
    created_at: datetime = Field(default_factory=datetime.utcnow)

class RasterMetadata(BaseModel):
    filename: str
    width: int
    height: int
    count: int
    crs: Optional[str] = None
    bounds: Optional[List[float]] = None

class RasterInspectionResult(BaseModel):
    image_id: str
    filename: str
    modality: str = Field(..., description="Detected modality: 'SAR' or 'Optical / Multispectral'")
    width: int
    height: int
    num_bands: int
    crs: str
    bounds: List[float] = Field(..., description="Spatial bounds [minx, miny, maxx, maxy]")
    pixel_resolution: List[float] = Field(..., description="Pixel resolution [x_res, y_res]")
    dtype: str
    preview_url: str
    metadata: Dict[str, Any] = {}

class CoRegistrationReport(BaseModel):
    is_coregistered: bool
    crs_match: bool
    crs_image1: str
    crs_image2: str
    overlap_percentage: float
    iou: float
    intersection_bounds: Optional[List[float]] = None
    details: str

class UploadReport(BaseModel):
    status: str = "success"
    total_files: int
    processed_rasters: List[RasterInspectionResult]
    co_registration: Optional[CoRegistrationReport] = None
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

TaskType = Literal[
    "single_image_vqa",
    "text_guided_grounding",
    "bitemporal_change_detection",
    "optical_sar_fusion",
]

class InputConfiguration(BaseModel):
    image_count: int
    modalities: List[str]
    temporal_status: str

class ExecutionTrace(BaseModel):
    task_type: TaskType
    tool_name: str
    input_configuration: InputConfiguration
    execution_parameters: Dict[str, Any]
    rationale: str
    confidence_score: float

class AgentQueryRequest(BaseModel):
    query: str = Field(..., description="Natural language satellite query or instruction")
    image_ids: List[str] = Field(default=[], description="List of uploaded GeoTIFF image IDs")

class AgentQueryResponse(BaseModel):
    query_id: str
    query: str
    answer: str
    trace: ExecutionTrace
    results: Dict[str, Any] = {}
    latency_ms: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
