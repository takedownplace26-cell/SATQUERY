"""
SatQuery AI - Single-Image Visual Question Answering (VQA) Specialist Tool
Performs deep multimodal Earth Observation scene interpretation.
"""

import logging
from typing import Dict, Any
from ..model_manager import model_manager
from ..geospatial import IMAGE_METADATA_REGISTRY

logger = logging.getLogger("vqa_tool")

async def run_single_image_vqa_tool(
    image_id: str,
    query: str,
    exec_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Runs single-image visual question answering on a satellite raster.
    """
    meta = IMAGE_METADATA_REGISTRY.get(image_id, {})

    raw_inference = await model_manager.run_multimodal_inference(
        system_prompt_key="SINGLE_IMAGE_VQA",
        user_prompt=query,
        image_ids=[image_id],
        images_meta=[meta],
    )

    return {
        "tool_name": "single_image_vqa_tool",
        "target_image_id": image_id,
        "detail_level": exec_params.get("detail_level", "comprehensive"),
        "raw_inference": raw_inference,
        "text_response": raw_inference,
        "confidence": 0.95,
    }
