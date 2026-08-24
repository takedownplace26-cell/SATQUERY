import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from ..config import settings
from ..models.schemas import RasterMetadata

class RasterService:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or settings.DATA_DIR
        self.uploads_dir = self.data_dir / "uploads"
        self.tiles_dir = self.data_dir / "tiles"

    def get_raster_metadata(self, file_path: Path) -> RasterMetadata:
        """Inspect and return metadata for a GeoTIFF raster file."""
        try:
            import rasterio
            with rasterio.open(file_path) as src:
                bounds = [src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top]
                crs_str = str(src.crs) if src.crs else "Unknown"
                return RasterMetadata(
                    filename=file_path.name,
                    width=src.width,
                    height=src.height,
                    count=src.count,
                    crs=crs_str,
                    bounds=bounds,
                )
        except Exception:
            # Fallback when rasterio cannot parse or placeholder is used
            return RasterMetadata(
                filename=file_path.name,
                width=1024,
                height=1024,
                count=3,
                crs="EPSG:4326 (Placeholder)",
                bounds=[-180.0, -90.0, 180.0, 90.0],
            )

    def list_uploaded_rasters(self) -> List[str]:
        """List all GeoTIFF files currently in scratchpad."""
        if not self.uploads_dir.exists():
            return []
        return [f.name for f in self.uploads_dir.glob("*.tif*")]

raster_service = RasterService()
