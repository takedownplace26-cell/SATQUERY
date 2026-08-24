import asyncio
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure root path is included
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.main import app
from backend.services.geospatial import IMAGE_METADATA_REGISTRY
from backend.services.tools import (
    run_grounding_tool,
    run_optical_sar_tool,
    run_change_detection_tool,
    normalized_box_to_geo_feature,
)
from backend.services.agent_controller import agent_controller

# Populate test metadata in registry
opt_meta = {
    "image_id": "opt-test-101",
    "filename": "sentinel2_california.tif",
    "modality": "Optical / Multispectral",
    "width": 1024,
    "height": 1024,
    "num_bands": 4,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.3, 37.9],
    "pixel_resolution": [10.0, 10.0],
}

opt_meta_t2 = {
    "image_id": "opt-test-102",
    "filename": "sentinel2_california_t2.tif",
    "modality": "Optical / Multispectral",
    "width": 1024,
    "height": 1024,
    "num_bands": 4,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.3, 37.9],
    "pixel_resolution": [10.0, 10.0],
}

sar_meta = {
    "image_id": "sar-test-101",
    "filename": "sentinel1_california_sar.tif",
    "modality": "SAR",
    "width": 1024,
    "height": 1024,
    "num_bands": 1,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.3, 37.9],
    "pixel_resolution": [10.0, 10.0],
}

IMAGE_METADATA_REGISTRY["opt-test-101"] = opt_meta
IMAGE_METADATA_REGISTRY["opt-test-102"] = opt_meta_t2
IMAGE_METADATA_REGISTRY["sar-test-101"] = sar_meta

async def test_specialist_tools():
    print("=== Testing Specialist Tools in /backend/services/tools/ ===")

    # 1. Test Grounding Tool (Coordinate transformation & Gemini instruction format)
    print("\n--- 1. Testing grounding_tool.py ---")
    box_1000 = [200, 300, 600, 800]  # [ymin, xmin, ymax, xmax]
    geo_feat, p_box = normalized_box_to_geo_feature(
        box_1000=box_1000,
        bounds=opt_meta["bounds"],
        width=opt_meta["width"],
        height=opt_meta["height"],
        label="Water Reservoir",
    )
    print("Normalized Input [ymin, xmin, ymax, xmax]:", box_1000)
    print("Calculated Pixel Box [px_min, py_min, px_max, py_max]:", p_box)
    print("GeoJSON Coordinates:", geo_feat["geometry"]["coordinates"])
    assert p_box == [307.2, 204.8, 819.2, 614.4], "Pixel coordinate conversion error"
    assert len(geo_feat["geometry"]["coordinates"][0]) == 5, "GeoJSON Polygon must have 5 points (closed ring)"

    ground_res = await run_grounding_tool(
        image_id="opt-test-101",
        query="Highlight the water bodies and buildings",
    )
    print("Grounding Tool Text Response Preview:\n", ground_res["text_response"])
    print("Number of Spatial Features:", len(ground_res["spatial_features"]))
    assert "spatial_features" in ground_res and len(ground_res["spatial_features"]) > 0
    assert ground_res["confidence"] > 0.90

    # 2. Test Optical + SAR Tool (Joint spectral and microwave correlation)
    print("\n--- 2. Testing optical_sar_tool.py ---")
    opt_sar_res = await run_optical_sar_tool(
        optical_image_id="opt-test-101",
        sar_image_id="sar-test-101",
        query="Analyze structural features and water boundaries using joint optical and SAR data",
    )
    print("Optical Evidence:\n", opt_sar_res["optical_evidence"])
    print("SAR Backscatter Evidence:\n", opt_sar_res["sar_evidence"])
    print("Joint Synthesis:\n", opt_sar_res["joint_synthesis"])
    assert "double-bounce" in opt_sar_res["sar_evidence"]
    assert "NIR" in opt_sar_res["optical_evidence"] or "spectral" in opt_sar_res["optical_evidence"].lower()
    assert opt_sar_res["confidence"] > 0.95

    # 3. Test Change Detection Tool (Semantic change categories & bounding regions)
    print("\n--- 3. Testing change_detection_tool.py ---")
    cd_res = await run_change_detection_tool(
        time1_image_id="opt-test-101",
        time2_image_id="opt-test-102",
        query="Has built-up area increased between T1 and T2?",
    )
    print("Change Categories Detected:", cd_res["change_categories"])
    print("Change Regions (GeoJSON):", len(cd_res["change_regions"]))
    print("Change Metrics:", cd_res["metrics"])
    assert len(cd_res["change_categories"]) > 0
    assert any("Urban" in cat or "Vegetation" in cat for cat in cd_res["change_categories"])
    assert len(cd_res["change_regions"]) > 0

    # 4. Test Controller End-to-End Routing
    print("\n--- 4. Testing Agentic Controller with Qwen2-VL Specialist Tools ---")
    ans, trace, results = await agent_controller.route_and_execute_task(
        query="Highlight and locate the main runway in the scene",
        images_metadata=[opt_meta],
    )
    print("Controller Selected Tool:", trace.tool_name)
    print("Auditable Rationale:", trace.rationale)
    print("Trace Task Type:", trace.task_type)
    print("Spatial Features in Results:", len(results.get("spatial_features", [])))
    assert trace.task_type == "text_guided_grounding"
    assert trace.tool_name == "text_guided_grounding_tool"
    assert len(results.get("spatial_features", [])) > 0

    print("\n>>> ALL QWEN2-VL SPECIALIST TOOL TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    asyncio.run(test_specialist_tools())
