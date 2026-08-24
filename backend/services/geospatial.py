import io
import uuid
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from PIL import Image
import rasterio
from rasterio.io import MemoryFile

from ..config import settings
from ..models.schemas import RasterInspectionResult, CoRegistrationReport

logger = logging.getLogger("geospatial_engine")

# In-memory registry storing inspected raster metadata by image_id
IMAGE_METADATA_REGISTRY: Dict[str, Dict[str, Any]] = {}

def percentile_stretch_to_8bit(
    band: np.ndarray,
    p_min: float = 2.0,
    p_max: float = 98.0,
) -> np.ndarray:
    """
    Applies a robust 2%-98% min-max percentile contrast stretch
    and normalizes satellite band values to standard 8-bit unsigned integers (0-255).
    """
    # Replace NaNs/Infs with 0
    band_clean = np.nan_to_num(band, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Calculate non-zero or finite mask for accurate percentile estimation
    valid_mask = np.isfinite(band_clean) & (band_clean > 0)
    if not np.any(valid_mask):
        valid_mask = np.isfinite(band_clean)
        
    if not np.any(valid_mask):
        return np.zeros_like(band_clean, dtype=np.uint8)

    v_min, v_max = np.percentile(band_clean[valid_mask], (p_min, p_max))
    
    if v_max <= v_min:
        v_min = float(np.min(band_clean))
        v_max = float(np.max(band_clean))
        if v_max <= v_min:
            return np.zeros_like(band_clean, dtype=np.uint8)

    # Contrast stretch and scale to 0-255
    stretched = np.clip((band_clean - v_min) / (v_max - v_min), 0.0, 1.0) * 255.0
    return stretched.astype(np.uint8)

def detect_modality(
    count: int,
    dtypes: tuple,
    filename: str,
    band_sample: Optional[np.ndarray] = None,
) -> str:
    """
    Heuristic to detect satellite modality:
    - 1-band (or backscatter/SAR characteristics) -> 'SAR'
    - 3-band (RGB) or 4-band (RGB + NIR) / multi-band -> 'Optical / Multispectral'
    """
    fname_lower = filename.lower()
    if any(k in fname_lower for k in ["sar", "risat", "sentinel1", "s1", "grd", "slc", "radar", "c-band", "l-band"]):
        return "SAR"
        
    if count == 1:
        if band_sample is not None and (np.issubdtype(band_sample.dtype, np.floating) or "float" in str(dtypes[0])):
            return "SAR"
        return "SAR"
    elif count in (3, 4) or count > 4:
        return "Optical / Multispectral"
    elif count == 2:
        return "SAR (Dual-Polarization)"
    
    return "Optical / Multispectral"

def inspect_and_process_raster(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Ingests, inspects, and processes a GeoTIFF raster:
    1. Extracts metadata: dimensions, bands, CRS, bounds, pixel resolution, dtype.
    2. Runs modality detection heuristic (SAR vs. Optical).
    3. Normalizes and converts to web-optimized 8-bit RGB PNG with 2%-98% percentile stretch.
    4. Saves preview to /backend/data/cache/{image_id}.png and returns structured metadata.
    """
    image_id = str(uuid.uuid4())
    
    with MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            width = int(src.width)
            height = int(src.height)
            count = int(src.count)
            crs_str = str(src.crs) if src.crs else "Unknown"
            
            bounds = [
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ]
            
            transform = src.transform
            pixel_res = [abs(float(transform.a)), abs(float(transform.e))]
            dtypes = src.dtypes
            
            # Read first band for modality heuristic
            first_band = src.read(1)
            modality = detect_modality(count, dtypes, filename, first_band)
            
            # Render RGB preview
            if count == 1:
                # Grayscale / SAR: Single band stretched to RGB
                stretched_gray = percentile_stretch_to_8bit(first_band)
                rgb_arr = np.stack([stretched_gray, stretched_gray, stretched_gray], axis=-1)
            elif count >= 3:
                # RGB Multi-band
                r = percentile_stretch_to_8bit(src.read(1))
                g = percentile_stretch_to_8bit(src.read(2))
                b = percentile_stretch_to_8bit(src.read(3))
                rgb_arr = np.stack([r, g, b], axis=-1)
            else:
                stretched_gray = percentile_stretch_to_8bit(first_band)
                rgb_arr = np.stack([stretched_gray, stretched_gray, stretched_gray], axis=-1)

    # Save preview image to cache directory
    preview_filename = f"{image_id}.png"
    preview_path = settings.CACHE_DIR / preview_filename
    img = Image.fromarray(rgb_arr)
    img.save(preview_path, format="PNG", optimize=True)
    
    preview_url = f"/cache/{preview_filename}"
    
    result = {
        "image_id": image_id,
        "filename": filename,
        "modality": modality,
        "width": width,
        "height": height,
        "num_bands": count,
        "crs": crs_str,
        "bounds": bounds,
        "pixel_resolution": pixel_res,
        "dtype": str(dtypes[0]) if dtypes else "unknown",
        "preview_url": preview_url,
        "local_path": str(preview_path),
        "metadata": {
            "driver": "GTiff",
            "percentile_stretched": True,
            "stretch_min_pct": 2.0,
            "stretch_max_pct": 98.0,
        },
    }
    
    # Store in memory registry for rapid specialist tool retrieval
    IMAGE_METADATA_REGISTRY[image_id] = result
    return result

def compute_coregistration(img1: Dict[str, Any], img2: Dict[str, Any]) -> CoRegistrationReport:
    """
    Computes spatial co-registration report between two rasters:
    1. Verifies CRS compatibility.
    2. Calculates bounding box intersection and Intersection-over-Union (IoU).
    3. Calculates overlap percentage.
    """
    crs1 = img1.get("crs", "")
    crs2 = img2.get("crs", "")
    crs_match = bool(crs1 and crs2 and crs1.lower() == crs2.lower())
    
    b1 = img1.get("bounds", [0, 0, 0, 0])
    b2 = img2.get("bounds", [0, 0, 0, 0])
    
    # b = [minx, miny, maxx, maxy]
    ix_min = max(b1[0], b2[0])
    iy_min = max(b1[1], b2[1])
    ix_max = min(b1[2], b2[2])
    iy_max = min(b1[3], b2[3])
    
    if ix_max > ix_min and iy_max > iy_min:
        intersection_area = (ix_max - ix_min) * (iy_max - iy_min)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union_area = area1 + area2 - intersection_area
        
        iou = float(intersection_area / union_area) if union_area > 0 else 0.0
        overlap_pct = float((intersection_area / min(area1, area2)) * 100.0) if min(area1, area2) > 0 else 0.0
        intersection_bounds = [ix_min, iy_min, ix_max, iy_max]
        is_coregistered = bool(crs_match and iou > 0.40)
        
        details = (
            f"Valid spatial overlap found: {overlap_pct:.2f}% overlap with {iou:.4f} IoU. "
            f"CRS match: {crs_match} ({crs1})."
        )
    else:
        iou = 0.0
        overlap_pct = 0.0
        intersection_bounds = None
        is_coregistered = False
        details = f"No spatial bounding intersection between '{img1.get('filename')}' and '{img2.get('filename')}'."
        
    return CoRegistrationReport(
        is_coregistered=is_coregistered,
        crs_match=crs_match,
        crs_image1=crs1,
        crs_image2=crs2,
        overlap_percentage=overlap_pct,
        iou=iou,
        intersection_bounds=intersection_bounds,
        details=details,
    )

# Alias for backwards compatibility with tests
validate_co_registration = compute_coregistration

