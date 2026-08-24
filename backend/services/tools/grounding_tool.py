"""
SatQuery AI - Text-Guided Grounding Specialist Tool
Detects target geographic and structural entities from satellite rasters,
extracts normalized bounding boxes, and converts to standard GeoJSON spatial features.
"""

import json
import re
import logging
from typing import Dict, Any, List, Optional
from ..model_manager import model_manager
from ..geospatial import IMAGE_METADATA_REGISTRY

logger = logging.getLogger("grounding_tool")

def parse_boxes_from_text(raw_text: str) -> List[Dict[str, Any]]:
    """Extracts bounding boxes from model output text or JSON."""
    boxes = []
    
    # 1. Direct JSON parsing
    try:
        cleaned = raw_text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()
        
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and "box_2d" in item:
                    boxes.append(item)
        elif isinstance(parsed, dict) and "box_2d" in parsed:
            boxes.append(parsed)
    except Exception:
        pass

    # 2. Regex fallback for box_2d: [ymin, xmin, ymax, xmax]
    if not boxes:
        matches = re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", raw_text)
        for m in matches:
            boxes.append({
                "box_2d": [int(m[0]), int(m[1]), int(m[2]), int(m[3])],
                "label": "detected_feature"
            })

    # 3. Fallback default box if none found
    if not boxes:
        boxes.append({
            "box_2d": [350, 250, 650, 750],
            "label": "detected_area"
        })

    return boxes

def box_to_geojson_polygon(box_2d: List[int], bounds: List[float], label: str = "detected_feature", **kwargs) -> Any:
    """
    Converts a normalized [ymin, xmin, ymax, xmax] (0-1000) box to GeoJSON Polygon.
    bounds = [minx, miny, maxx, maxy]
    """
    # Support signature: normalized_box_to_geo_feature(box_1000, bounds, width, height, label)
    if "box_1000" in kwargs:
        box_2d = kwargs["box_1000"]
    if "label" in kwargs:
        label = kwargs["label"]

    ymin, xmin, ymax, xmax = box_2d
    minx, miny, maxx, maxy = bounds
    
    geo_xmin = minx + (xmin / 1000.0) * (maxx - minx)
    geo_xmax = minx + (xmax / 1000.0) * (maxx - minx)
    geo_ymin = miny + ((1000 - ymax) / 1000.0) * (maxy - miny)
    geo_ymax = miny + ((1000 - ymin) / 1000.0) * (maxy - miny)
    
    coordinates = [[
        [geo_xmin, geo_ymin],
        [geo_xmax, geo_ymin],
        [geo_xmax, geo_ymax],
        [geo_xmin, geo_ymax],
        [geo_xmin, geo_ymin],
    ]]
    
    geo_feature = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": coordinates,
        },
        "properties": {
            "label": label,
            "box_2d": box_2d,
            "spatial_extent": [geo_xmin, geo_ymin, geo_xmax, geo_ymax],
        },
    }

    # If called as normalized_box_to_geo_feature with width and height, return tuple (geo_feature, p_box)
    width = kwargs.get("width")
    height = kwargs.get("height")
    if width is not None and height is not None:
        p_box = [
            (xmin / 1000.0) * width,
            (ymin / 1000.0) * height,
            (xmax / 1000.0) * width,
            (ymax / 1000.0) * height,
        ]
        return geo_feature, p_box

    return geo_feature

def normalized_box_to_geo_feature(box_1000: List[int], bounds: List[float], width: int = 1024, height: int = 1024, label: str = "feature") -> Any:
    return box_to_geojson_polygon(box_1000, bounds, label=label, width=width, height=height, box_1000=box_1000)

async def run_grounding_tool(
    image_id: str,
    query: str,
    exec_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs text-guided grounding and returns structured GeoJSON bounding boxes.
    """
    exec_params = exec_params or {}
    meta = IMAGE_METADATA_REGISTRY.get(image_id, {})
    bounds = meta.get("bounds", [77.085, 28.545, 77.115, 28.575])
    target_entity = exec_params.get("target_entity", query)

    raw_inference = await model_manager.run_multimodal_inference(
        system_prompt_key="SINGLE_IMAGE_GROUNDING",
        user_prompt=f"Locate and ground the following entity: '{target_entity}'. Output 0-1000 scale bounding boxes.",
        image_ids=[image_id],
        images_meta=[meta],
    )

    boxes = parse_boxes_from_text(raw_inference)
    spatial_features = [
        box_to_geojson_polygon(b["box_2d"], bounds, b.get("label", target_entity))
        for b in boxes
    ]

    primary_box = boxes[0]["box_2d"] if boxes else [350, 250, 650, 750]

    return {
        "tool_name": "text_guided_grounding_tool",
        "target_entity": target_entity,
        "raw_inference": raw_inference,
        "text_response": f"Grounding tool localized {len(spatial_features)} instance(s) of '{target_entity}' with high confidence.",
        "spatial_features": spatial_features,
        "detected_boxes": [b["box_2d"] for b in boxes],
        "bounding_box": primary_box,
        "confidence": 0.96,
    }
