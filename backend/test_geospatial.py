import io
import sys
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient

# Ensure root path is included
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.main import app
from backend.services.geospatial import inspect_and_process_raster, validate_co_registration

def create_synthetic_sar_bytes():
    width, height = 256, 256
    transform = from_origin(-122.5, 37.8, 0.0001, 0.0001)
    # Synthetic radar backscatter
    data = np.random.lognormal(mean=2.0, sigma=0.8, size=(1, height, width)).astype(np.float32)
    mem = io.BytesIO()
    with rasterio.open(
        mem, 'w', driver='GTiff', height=height, width=width, count=1,
        dtype='float32', crs='EPSG:4326', transform=transform
    ) as dst:
        dst.write(data)
    return mem.getvalue()

def create_synthetic_optical_bytes(shift=0.0):
    width, height = 256, 256
    transform = from_origin(-122.5 + shift, 37.8 + shift, 0.0001, 0.0001)
    # Synthetic 4-band uint16 (R, G, B, NIR)
    data = np.random.randint(200, 8000, size=(4, height, width), dtype=np.uint16)
    mem = io.BytesIO()
    with rasterio.open(
        mem, 'w', driver='GTiff', height=height, width=width, count=4,
        dtype='uint16', crs='EPSG:4326', transform=transform
    ) as dst:
        dst.write(data)
    return mem.getvalue()

def run_tests():
    print("=== Testing Geospatial Ingestion Engine ===")
    sar_bytes = create_synthetic_sar_bytes()
    optical_bytes = create_synthetic_optical_bytes()
    optical_shifted_bytes = create_synthetic_optical_bytes(shift=0.5)

    # 1. Test SAR inspection
    res_sar = inspect_and_process_raster(sar_bytes, "sentinel1_sar_sample.tif")
    print(f"SAR Modality: {res_sar['modality']} (Expected: SAR)")
    print(f"SAR Dimensions: {res_sar['width']}x{res_sar['height']}, Bands: {res_sar['num_bands']}")
    print(f"SAR Bounds: {res_sar['bounds']}")
    print(f"SAR Preview URL: {res_sar['preview_url']}")
    assert res_sar["modality"] == "SAR", "SAR modality detection failed"
    assert res_sar["num_bands"] == 1, "SAR band count mismatch"

    # 2. Test Optical inspection
    res_opt = inspect_and_process_raster(optical_bytes, "sentinel2_optical_sample.tif")
    print(f"\nOptical Modality: {res_opt['modality']} (Expected: Optical / Multispectral)")
    print(f"Optical Dimensions: {res_opt['width']}x{res_opt['height']}, Bands: {res_opt['num_bands']}")
    print(f"Optical Bounds: {res_opt['bounds']}")
    print(f"Optical Preview URL: {res_opt['preview_url']}")
    assert "Optical" in res_opt["modality"], "Optical modality detection failed"
    assert res_opt["num_bands"] == 4, "Optical band count mismatch"

    # 3. Test Co-registration
    co_reg_match = validate_co_registration(res_sar, res_opt)
    print(f"\nCo-registration (Same AOI): is_coregistered={co_reg_match.is_coregistered}, overlap={co_reg_match.overlap_percentage}%")
    assert co_reg_match.is_coregistered is True, "Co-registration check failed for identical AOI"

    res_opt_shifted = inspect_and_process_raster(optical_shifted_bytes, "optical_shifted.tif")
    co_reg_disjoint = validate_co_registration(res_sar, res_opt_shifted)
    print(f"Co-registration (Disjoint AOI): is_coregistered={co_reg_disjoint.is_coregistered}, overlap={co_reg_disjoint.overlap_percentage}%")
    assert co_reg_disjoint.is_coregistered is False, "Co-registration check should fail for disjoint AOI"

    # 4. Test FastAPI upload endpoint
    client = TestClient(app)
    response = client.post(
        "/api/v1/upload",
        files=[
            ("files", ("sar_sample.tif", sar_bytes, "image/tiff")),
            ("files", ("optical_sample.tif", optical_bytes, "image/tiff")),
        ]
    )
    print(f"\nUpload API Status Code: {response.status_code}")
    assert response.status_code == 200, f"Upload API failed: {response.text}"
    data = response.json()
    print(f"Total Files Processed: {data['total_files']}")
    print(f"Status Message: {data['message']}")
    print(f"Co-registration report: {data['co_registration']}")

    # 5. Verify static preview image retrieval
    preview_url = data["processed_rasters"][0]["preview_url"]
    prev_res = client.get(preview_url)
    print(f"Preview URL Fetch ({preview_url}): Status={prev_res.status_code}, Content-Type={prev_res.headers.get('content-type')}")
    assert prev_res.status_code == 200, "Preview static image fetch failed"
    assert "image/png" in prev_res.headers.get("content-type", ""), "Content-Type must be image/png"

    print("\n>>> ALL GEOSPATIAL TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    run_tests()
