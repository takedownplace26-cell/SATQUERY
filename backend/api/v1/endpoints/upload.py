from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from backend.models.schemas import UploadReport, RasterInspectionResult, CoRegistrationReport
from backend.services.geospatial import inspect_and_process_raster, compute_coregistration

router = APIRouter()

@router.post("", response_model=UploadReport)
async def upload_rasters(files: List[UploadFile] = File(...)):
    """
    Ingests, inspects, and processes multiple satellite GeoTIFF rasters:
    - Extracts spatial CRS, bounding boxes, resolution, dtype, and bands.
    - Classifies modality (SAR vs. Optical).
    - Normalizes values with 2%-98% percentile stretch to 8-bit RGB preview.
    - Evaluates dual-image co-registration and spatial overlap if 2 rasters provided.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    processed_results: List[RasterInspectionResult] = []

    for file in files:
        try:
            content = await file.read()
            raster_data = inspect_and_process_raster(content, file.filename or "satellite_raster.tif")
            
            processed_results.append(
                RasterInspectionResult(
                    image_id=raster_data["image_id"],
                    filename=raster_data["filename"],
                    modality=raster_data["modality"],
                    width=raster_data["width"],
                    height=raster_data["height"],
                    num_bands=raster_data["num_bands"],
                    crs=raster_data["crs"],
                    bounds=raster_data["bounds"],
                    pixel_resolution=raster_data["pixel_resolution"],
                    dtype=raster_data["dtype"],
                    preview_url=raster_data["preview_url"],
                    metadata=raster_data["metadata"],
                )
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to process '{file.filename}': {str(e)}")

    co_reg_report: CoRegistrationReport = None
    if len(processed_results) == 2:
        img1_dict = processed_results[0].dict()
        img2_dict = processed_results[1].dict()
        co_reg_report = compute_coregistration(img1_dict, img2_dict)

    return UploadReport(
        status="success",
        total_files=len(processed_results),
        processed_rasters=processed_results,
        co_registration=co_reg_report,
        message=f"Successfully ingested and processed {len(processed_results)} satellite raster(s).",
    )
