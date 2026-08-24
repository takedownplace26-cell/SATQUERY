"""
SatQuery AI - Verification Test for Intent Routing & Live Multimodal Vision Inference
Tests:
1. Intent Routing with 2 images loaded:
   - General question ("what is this on screen right now") -> single_image_vqa_tool
   - Change question ("what changed between T1 and T2") -> bitemporal_change_detection_tool
   - Grounding question ("highlight the runway") -> text_guided_grounding_tool
   - Fusion question ("correlate optical and sar data") -> optical_sar_fusion_tool
2. Live Vision Inference:
   - Ingests real satellite images and tests live Gemini 2.5 Flash / VLM analysis.
"""

import sys
import asyncio
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.geospatial import IMAGE_METADATA_REGISTRY
from backend.services.model_manager import resolve_image_file, model_manager
from backend.services.agent_controller import agent_controller
from backend.models.schemas import ExecutionTrace

# Setup test image metadata in registry
img1_meta = {
    "image_id": "test-harbor-opt",
    "filename": "01_harbor_port_cartosat.tif",
    "modality": "Optical / Multispectral",
    "width": 512,
    "height": 512,
    "num_bands": 3,
    "crs": "EPSG:4326",
    "bounds": [72.8, 18.9, 72.9, 19.0],
}

img2_meta = {
    "image_id": "test-flood-sar",
    "filename": "01_flood_inundation_risat.tif",
    "modality": "SAR",
    "width": 512,
    "height": 512,
    "num_bands": 1,
    "crs": "EPSG:4326",
    "bounds": [72.8, 18.9, 72.9, 19.0],
}

img_t1 = {
    "image_id": "test-change-t1",
    "filename": "01_deforestation_burn_t1.tif",
    "modality": "Optical / Multispectral",
    "width": 512,
    "height": 512,
    "num_bands": 3,
    "crs": "EPSG:4326",
    "bounds": [-55.1, -10.2, -55.0, -10.1],
}

img_t2 = {
    "image_id": "test-change-t2",
    "filename": "01_deforestation_burn_t2.tif",
    "modality": "Optical / Multispectral",
    "width": 512,
    "height": 512,
    "num_bands": 3,
    "crs": "EPSG:4326",
    "bounds": [-55.1, -10.2, -55.0, -10.1],
}

IMAGE_METADATA_REGISTRY["test-harbor-opt"] = img1_meta
IMAGE_METADATA_REGISTRY["test-flood-sar"] = img2_meta
IMAGE_METADATA_REGISTRY["test-change-t1"] = img_t1
IMAGE_METADATA_REGISTRY["test-change-t2"] = img_t2

async def run_verification_tests():
    print("================================================================================")
    print("SATQUERY AI: INTENT ROUTING & LIVE VISION INFERENCE VERIFICATION")
    print("================================================================================")

    # -------------------------------------------------------------------------
    # TEST 1: Intent Routing with 2 Images Loaded (Resolves Issue 1)
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Testing Intent Routing with 2 loaded images...")
    two_images = [img_t1, img_t2]

    # 1A: General Question -> MUST route to single_image_vqa (NOT bitemporal_change)
    q_general = "what is this on screen right now"
    ans, trace, res = await agent_controller.route_and_execute_task(q_general, two_images)
    print(f"\nQuery: '{q_general}' (with 2 images loaded)")
    print(f"-> Routed Task Type: {trace.task_type}")
    print(f"-> Selected Tool: {trace.tool_name}")
    print(f"-> Rationale: {trace.rationale}")
    assert trace.task_type == "single_image_vqa", f"Expected single_image_vqa but got {trace.task_type}"
    assert trace.tool_name == "single_image_vqa_tool"
    print("   [PASS] Successfully routed general question on 2 loaded images to single_image_vqa_tool!")

    # 1B: Explicit Change Question -> MUST route to bitemporal_change_detection
    q_change = "what changed between these two dates and where is the difference"
    ans_c, trace_c, res_c = await agent_controller.route_and_execute_task(q_change, two_images)
    print(f"\nQuery: '{q_change}' (with 2 images loaded)")
    print(f"-> Routed Task Type: {trace_c.task_type}")
    print(f"-> Selected Tool: {trace_c.tool_name}")
    assert trace_c.task_type == "bitemporal_change_detection"
    assert trace_c.tool_name == "bitemporal_change_detection_tool"
    print("   [PASS] Successfully routed change comparison query to bitemporal_change_detection_tool!")

    # 1C: Spatial Grounding Question -> MUST route to text_guided_grounding
    q_ground = "highlight the cleared areas"
    ans_g, trace_g, res_g = await agent_controller.route_and_execute_task(q_ground, [img_t1])
    print(f"\nQuery: '{q_ground}'")
    print(f"-> Routed Task Type: {trace_g.task_type}")
    print(f"-> Selected Tool: {trace_g.tool_name}")
    assert trace_g.task_type == "text_guided_grounding"
    assert trace_g.tool_name == "text_guided_grounding_tool"
    print("   [PASS] Successfully routed spatial grounding query to text_guided_grounding_tool!")

    # 1D: Cross-Modal Fusion Question -> MUST route to optical_sar_fusion
    q_fusion = "fuse optical and sar radar data to see through cloud cover"
    ans_f, trace_f, res_f = await agent_controller.route_and_execute_task(q_fusion, [img1_meta, img2_meta])
    print(f"\nQuery: '{q_fusion}'")
    print(f"-> Routed Task Type: {trace_f.task_type}")
    print(f"-> Selected Tool: {trace_f.tool_name}")
    assert trace_f.task_type == "optical_sar_fusion"
    assert trace_f.tool_name == "optical_sar_fusion_tool"
    print("   [PASS] Successfully routed cross-modal query to optical_sar_fusion_tool!")

    # -------------------------------------------------------------------------
    # TEST 2: Live Vision Inference on Authentic Image (Resolves Issue 2)
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Testing Live Vision Multimodal Analysis on Harbor Image...")
    q_vqa = "Describe the maritime vessels and port infrastructure visible in this image."
    ans_live, trace_live, res_live = await agent_controller.route_and_execute_task(q_vqa, [img1_meta])
    print(f"\nQuery: '{q_vqa}'")
    print(f"Live Vision Answer:\n{ans_live}\n")
    print(f"Execution Latency: {res_live.get('metrics', {}).get('latency_ms')} ms")
    print(f"Confidence Score: {trace_live.confidence_score}")
    assert len(ans_live) > 30, "Live vision answer should be comprehensive"
    assert "port" in ans_live.lower() or "vessel" in ans_live.lower() or "ship" in ans_live.lower() or "water" in ans_live.lower() or "maritime" in ans_live.lower() or "terminal" in ans_live.lower()
    print("   [PASS] Real live vision analysis successfully executed and fact-grounded!")

    print("\n================================================================================")
    print("ALL VERIFICATION TESTS COMPLETED SUCCESSFULLY (100% PASSED)!")
    print("================================================================================")

if __name__ == "__main__":
    asyncio.run(run_verification_tests())
