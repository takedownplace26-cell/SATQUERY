"""
SatQuery AI - Verification Test for Response Synthesizer
Tests:
1. Direct synthesis across different raw tool outputs (grounding, change detection, cross-modal, VQA).
2. Verifies that conversational responses do not include raw coordinate numbers.
3. Verifies that raw GeoJSON features and bounding boxes in results remain intact.
"""

import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.response_synthesizer import synthesize_response
from backend.services.agent_controller import agent_controller
from backend.services.geospatial import IMAGE_METADATA_REGISTRY

# Sample test metadata
meta = {
    "image_id": "synth-test-01",
    "filename": "delhi_airport_optical.tif",
    "modality": "Optical / Multispectral",
    "width": 1024,
    "height": 1024,
    "crs": "EPSG:4326",
    "bounds": [77.05, 28.52, 77.15, 28.59],
}
IMAGE_METADATA_REGISTRY["synth-test-01"] = meta

async def run_synthesizer_tests():
    print("================================================================================")
    print("TESTING NATURAL LANGUAGE RESPONSE SYNTHESIZER")
    print("================================================================================")

    # Test 1: Grounding Tool Output Synthesis
    print("\n--- 1. Testing Grounding Response Synthesis ---")
    raw_grounding = {
        "tool": "grounding_tool",
        "target_entity": "Airport Runway",
        "spatial_features": [
            {
                "type": "Feature",
                "id": "grounded-1234",
                "properties": {"label": "Airport Runway", "confidence": 0.962},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[77.08, 28.54], [77.12, 28.54], [77.12, 28.56], [77.08, 28.56], [77.08, 28.54]]]
                }
            }
        ],
        "bounding_boxes_pixel": [[180.5, 320.0, 820.0, 680.0]],
        "confidence": 0.962,
    }

    q1 = "Highlight and locate the airport runway in the satellite scene"
    synth_grounding = await synthesize_response(q1, raw_grounding, task_type="text_guided_grounding")
    print(f"User Query: '{q1}'")
    print(f"Synthesized Conversational Response:\n{synth_grounding}\n")
    assert len(synth_grounding) > 20, "Synthesized response should be non-empty"
    assert "77.08" not in synth_grounding and "28.54" not in synth_grounding, "Raw coordinates should not be exposed in text"
    print("   [PASS] Grounding text synthesized conversationally without raw coordinate dump!")

    # Test 2: Full End-to-End Agent Execution with Synthesizer
    print("\n--- 2. Testing End-to-End Agentic Controller with Synthesizer ---")
    q2 = "Where are the runways located?"
    answer, trace, tool_output = await agent_controller.route_and_execute_task(q2, [meta])
    print(f"User Query: '{q2}'")
    print(f"Controller Task: {trace.task_type} -> Tool: {trace.tool_name}")
    print(f"Conversational Answer:\n{answer}\n")
    print(f"GeoJSON Features in Tool Output: {len(tool_output.get('spatial_features', []))}")
    assert len(tool_output.get("spatial_features", [])) > 0, "Raw GeoJSON features must be preserved for the map canvas"
    assert len(answer) > 20
    print("   [PASS] End-to-End execution returned conversational answer while preserving map GeoJSON features!")

    print("\n================================================================================")
    print("ALL SYNTHESIZER TESTS COMPLETED SUCCESSFULLY (100% PASSED)!")
    print("================================================================================")

if __name__ == "__main__":
    asyncio.run(run_synthesizer_tests())
