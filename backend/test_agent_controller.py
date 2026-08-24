import asyncio
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure root path is included
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.main import app
from backend.services.agent_controller import agent_controller
from backend.services.geospatial import IMAGE_METADATA_REGISTRY

# Setup test metadata
optical_img1 = {
    "image_id": "opt-001",
    "filename": "sentinel2_2023.tif",
    "modality": "Optical / Multispectral",
    "width": 1024,
    "height": 1024,
    "num_bands": 4,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.4, 37.8],
    "pixel_resolution": [10.0, 10.0],
}

optical_img2 = {
    "image_id": "opt-002",
    "filename": "sentinel2_2024.tif",
    "modality": "Optical / Multispectral",
    "width": 1024,
    "height": 1024,
    "num_bands": 4,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.4, 37.8],
    "pixel_resolution": [10.0, 10.0],
}

sar_img = {
    "image_id": "sar-001",
    "filename": "sentinel1_grd.tif",
    "modality": "SAR",
    "width": 1024,
    "height": 1024,
    "num_bands": 1,
    "crs": "EPSG:4326",
    "bounds": [-122.5, 37.7, -122.4, 37.8],
    "pixel_resolution": [10.0, 10.0],
}

# Register into IMAGE_METADATA_REGISTRY
IMAGE_METADATA_REGISTRY["opt-001"] = optical_img1
IMAGE_METADATA_REGISTRY["opt-002"] = optical_img2
IMAGE_METADATA_REGISTRY["sar-001"] = sar_img

async def run_agent_tests():
    print("=== Testing ISRO Agentic Controller & Auditable Trace ===")

    # Test Case 1: 1 Image + Spatial Grounding Query
    q1 = "Highlight and locate the main runway in the satellite tile"
    ans1, trace1, res1 = await agent_controller.route_and_execute_task(q1, [optical_img1])
    print("\n--- Test Case 1: Text-guided Grounding ---")
    print(f"Query: {q1}")
    print(f"Task Type: {trace1.task_type} (Expected: text_guided_grounding)")
    print(f"Tool: {trace1.tool_name} (Expected: text_guided_grounding_tool)")
    print(f"Confidence: {trace1.confidence_score}")
    print(f"Rationale: {trace1.rationale}")
    print(f"Answer Preview: {ans1[:100]}...")
    assert trace1.task_type == "text_guided_grounding"
    assert trace1.tool_name == "text_guided_grounding_tool"
    assert trace1.input_configuration.image_count == 1
    assert "bounding_box" in res1

    # Test Case 2: 1 Image + General VQA Query
    q2 = "Describe the vegetation health and cloud coverage across this scene"
    ans2, trace2, res2 = await agent_controller.route_and_execute_task(q2, [optical_img1])
    print("\n--- Test Case 2: Single Image VQA ---")
    print(f"Query: {q2}")
    print(f"Task Type: {trace2.task_type} (Expected: single_image_vqa)")
    print(f"Tool: {trace2.tool_name} (Expected: single_image_vqa_tool)")
    print(f"Confidence: {trace2.confidence_score}")
    print(f"Rationale: {trace2.rationale}")
    assert trace2.task_type == "single_image_vqa"
    assert trace2.tool_name == "single_image_vqa_tool"

    # Test Case 3: 2 Images (Bi-temporal) + Change Detection Query
    q3 = "What changed between 2023 and 2024? Show urban growth difference"
    ans3, trace3, res3 = await agent_controller.route_and_execute_task(q3, [optical_img1, optical_img2])
    print("\n--- Test Case 3: Bi-temporal Change Detection ---")
    print(f"Query: {q3}")
    print(f"Task Type: {trace3.task_type} (Expected: bitemporal_change_detection)")
    print(f"Tool: {trace3.tool_name} (Expected: bitemporal_change_detection_tool)")
    print(f"Confidence: {trace3.confidence_score}")
    print(f"Rationale: {trace3.rationale}")
    print(f"Change Metrics: {res3.get('change_metrics')}")
    assert trace3.task_type == "bitemporal_change_detection"
    assert trace3.tool_name == "bitemporal_change_detection_tool"
    assert trace3.input_configuration.temporal_status == "bi_temporal_pair"

    # Test Case 4: 2 Images (1 Optical + 1 SAR) + Fusion Query
    q4 = "Fuse optical and SAR radar data to analyze ground features under cloud cover"
    ans4, trace4, res4 = await agent_controller.route_and_execute_task(q4, [optical_img1, sar_img])
    print("\n--- Test Case 4: Optical + SAR Sensor Fusion ---")
    print(f"Query: {q4}")
    print(f"Task Type: {trace4.task_type} (Expected: optical_sar_fusion)")
    print(f"Tool: {trace4.tool_name} (Expected: optical_sar_fusion_tool)")
    print(f"Confidence: {trace4.confidence_score}")
    print(f"Rationale: {trace4.rationale}")
    print(f"Fusion Details: {res4.get('fusion_details')}")
    assert trace4.task_type == "optical_sar_fusion"
    assert trace4.tool_name == "optical_sar_fusion_tool"
    assert trace4.input_configuration.temporal_status == "optical_sar_co_registered_pair"

    # Test Case 5: FastAPI Endpoint POST /api/v1/query
    client = TestClient(app)
    endpoint_payload = {
        "query": "Where is the port terminal in this tile?",
        "image_ids": ["opt-001"],
    }
    response = client.post("/api/v1/query", json=endpoint_payload)
    print(f"\n--- Test Case 5: FastAPI POST /api/v1/query Status: {response.status_code} ---")
    assert response.status_code == 200, f"API query failed: {response.text}"
    body = response.json()
    print("Query ID:", body["query_id"])
    print("Trace task_type:", body["trace"]["task_type"])
    print("Trace tool_name:", body["trace"]["tool_name"])
    print("Trace Rationale:", body["trace"]["rationale"])
    print("Trace Confidence:", body["trace"]["confidence_score"])
    print("Answer:", body["answer"][:120], "...")

    print("\n>>> ALL AGENTIC CONTROLLER TESTS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    asyncio.run(run_agent_tests())
