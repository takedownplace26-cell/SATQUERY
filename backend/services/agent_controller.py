"""
SatQuery AI - Unified Agentic Controller & Intent Router
Analyzes user query and image metadata, selects the exact tool from registry,
executes with constrained parameters, and produces an auditable execution trace.
"""

import uuid
import re
from typing import Dict, Any, List, Tuple, Optional
from ..config import settings
from ..models.schemas import (
    ExecutionTrace,
    InputConfiguration,
    TaskType,
    AgentQueryResponse,
)
from .tools import (
    run_single_image_vqa_tool,
    run_grounding_tool,
    run_cross_modal_tool,
    run_optical_sar_tool,
    run_change_detection_tool,
)
from .response_synthesizer import synthesize_response

# ============================================================================
# AGENTIC CONTROLLER & ROUTER
# ============================================================================

class AgenticController:
    """
    Core ISRO Agentic Controller:
    Analyzes query and satellite image metadata, selects the exact tool from registry,
    executes with constrained parameters, and generates an auditable execution trace.
    """

    def classify_and_route(
        self,
        query: str,
        images_metadata: List[Dict[str, Any]],
    ) -> Tuple[TaskType, str, InputConfiguration, Dict[str, Any], str, float]:
        """
        Determines the exact task type, tool, constrained parameters, rationale,
        and confidence score based on query semantics and input configuration.
        """
        image_count = len(images_metadata)
        modalities = [img.get("modality", "Unknown") for img in images_metadata]
        
        has_optical = any("optical" in m.lower() for m in modalities)
        has_sar = any("sar" in m.lower() for m in modalities)

        # Determine temporal status
        if image_count == 0:
            temporal_status = "no_images"
        elif image_count == 1:
            temporal_status = "single_temporal"
        elif image_count == 2:
            if has_optical and has_sar:
                temporal_status = "optical_sar_co_registered_pair"
            else:
                temporal_status = "bi_temporal_pair"
        else:
            temporal_status = "multi_temporal_stack"

        input_config = InputConfiguration(
            image_count=image_count,
            modalities=modalities,
            temporal_status=temporal_status,
        )

        query_lower = query.lower()

        # 1. Text-guided Grounding Keywords (Spatial localization / Bounding Box)
        grounding_keywords = [
            "highlight", "where is", "where are", "locate", "detect", "find", 
            "bounding box", "coordinates", "pinpoint", "show me where", "localize", 
            "segment", "bbox", "mark", "draw a box"
        ]
        is_grounding_query = any(k in query_lower for k in grounding_keywords)

        # 2. Bi-temporal Change Detection Keywords (Explicit Delta / Evolution / Comparison)
        change_keywords = [
            "what changed", "difference", "changes", "change", "compare", "before and after", 
            "expansion", "growth", "shrinkage", "deforestation", "damage", "increased", 
            "decreased", "loss", "transition", "depletion", "evolution", "delta", "over time",
            "has the built-up", "has urban", "has vegetation", "has water", "between t1 and t2"
        ]
        is_change_query = any(k in query_lower for k in change_keywords)

        # 3. Optical + SAR Fusion Keywords (Joint Sensor Synthesis / Cloud Penetration)
        fusion_keywords = [
            "fuse", "fusion", "sar optical", "optical sar", "radar optical", "all weather", 
            "penetrate", "joint", "both images", "optical and sar", "sar and optical", 
            "cross-modal", "cloud cover", "cloudy", "fog", "microwave backscatter"
        ]
        is_fusion_query = any(k in query_lower for k in fusion_keywords)

        # ====================================================================
        # INTENT ROUTING DECISION MATRIX
        # ====================================================================

        # CASE A: Optical + SAR Cross-Modal Fusion
        # Triggered when dual Optical & SAR images are provided or explicit SAR/radar fusion is requested
        if (image_count >= 2 and has_optical and has_sar) or (image_count >= 2 and is_fusion_query) or (is_fusion_query and ("sar" in query_lower or "radar" in query_lower)):
            task_type: TaskType = "optical_sar_fusion"
            tool_name = "optical_sar_fusion_tool"
            opt_id = images_metadata[0].get("image_id") if "optical" in modalities[0].lower() else (images_metadata[1].get("image_id") if len(images_metadata) > 1 else "opt")
            sar_id = images_metadata[1].get("image_id") if len(images_metadata) > 1 and "optical" in modalities[0].lower() else (images_metadata[0].get("image_id") if images_metadata else "sar")
            exec_params = {
                "optical_image_id": opt_id,
                "sar_image_id": sar_id,
                "fusion_mode": "all_weather_structural",
                "calibration": "sigma0_normalized",
            }
            rationale = (
                "Input contains complementary Optical and SAR modalities with joint reasoning intent. "
                "Routed to optical_sar_fusion_tool to correlate spectral reflectance with radar backscatter."
            )
            confidence = 0.98

        # CASE B: Bi-Temporal Change Detection
        elif image_count >= 2 and is_change_query:
            task_type: TaskType = "bitemporal_change_detection"
            tool_name = "bitemporal_change_detection_tool"
            exec_params = {
                "pre_event_image_id": images_metadata[0].get("image_id"),
                "post_event_image_id": images_metadata[1].get("image_id") if len(images_metadata) > 1 else images_metadata[0].get("image_id"),
                "change_threshold": 0.25,
                "analysis_window": "full_extent",
            }
            rationale = (
                "Dual-image input configuration with temporal comparison query. "
                "Routed to bitemporal_change_detection_tool for pixel-level differential and surface evolution analysis."
            )
            confidence = 0.97

        # CASE C: Text-Guided Grounding
        elif is_grounding_query:
            task_type: TaskType = "text_guided_grounding"
            tool_name = "text_guided_grounding_tool"
            
            # Extract clean target entity from query
            cleaned = re.sub(
                r"^(?:highlight\s+(?:and\s+)?(?:locate|find|detect)|where\s+is|where\s+are|highlight|locate|find|detect|segment|show\s+me)\s+(?:the\s+)?",
                "",
                query,
                flags=re.IGNORECASE,
            ).strip()
            cleaned = re.sub(
                r"\s+(?:in\s+the\s+scene|in\s+the\s+image|in\s+the\s+satellite\s+raster|in\s+the\s+satellite\s+scene|in\s+this\s+scene|in\s+this\s+image)$",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()
            target_entity = cleaned if cleaned else query.strip()
            target_meta = images_metadata[0] if image_count > 0 else {}
            exec_params = {
                "target_entity": target_entity,
                "confidence_threshold": 0.85,
                "spatial_crs": target_meta.get("crs", "EPSG:4326"),
                "target_image_id": target_meta.get("image_id"),
            }
            rationale = (
                f"Spatial localization intent detected for '{target_entity}'. "
                f"Routed to text_guided_grounding_tool to extract bounding box coordinates."
            )
            confidence = 0.96

        # CASE D: Single-Image Visual Question Answering (Default)
        else:
            task_type: TaskType = "single_image_vqa"
            tool_name = "single_image_vqa_tool"
            
            target_meta = images_metadata[-1] if image_count > 1 else (images_metadata[0] if image_count > 0 else {})
            target_id = target_meta.get("image_id", "default_img")
            
            exec_params = {
                "target_image_id": target_id,
                "detail_level": "comprehensive",
                "spectral_bands": target_meta.get("num_bands", 3),
                "radiometric_correction": True,
            }
            rationale = (
                f"Visual question answering intent for image '{target_meta.get('filename', target_id)}'. "
                f"Routed to single_image_vqa_tool for live multimodal scene interpretation."
            )
            confidence = 0.95

        return task_type, tool_name, input_config, exec_params, rationale, confidence

    async def route_and_execute_task(
        self,
        query: str,
        images_metadata: List[Dict[str, Any]],
    ) -> Tuple[str, ExecutionTrace, Dict[str, Any]]:
        """
        Executes the agentic workflow:
        1. Classifies intent & constructs auditable ExecutionTrace.
        2. Dispatches task to the exact tool from registry with live vision inputs.
        3. Returns final conversational answer, execution trace, and tool output payload.
        """
        # Intent Classification & Routing
        task_type, tool_name, input_config, exec_params, rationale, confidence = self.classify_and_route(
            query, images_metadata
        )

        trace = ExecutionTrace(
            task_type=task_type,
            tool_name=tool_name,
            input_configuration=input_config,
            execution_parameters=exec_params,
            rationale=rationale,
            confidence_score=confidence,
        )

        # Dispatch to Specialist Tool Registry
        if tool_name == "single_image_vqa_tool":
            target_id = exec_params.get("target_image_id") or (images_metadata[0].get("image_id") if images_metadata else "default_img")
            tool_output = await run_single_image_vqa_tool(target_id, query, exec_params)
        
        elif tool_name == "text_guided_grounding_tool":
            img = images_metadata[0] if images_metadata else {}
            img_id = exec_params.get("target_image_id") or img.get("image_id", "default_img")
            tool_output = await run_grounding_tool(img_id, query, exec_params)
        
        elif tool_name == "bitemporal_change_detection_tool":
            img1 = images_metadata[0] if len(images_metadata) > 0 else {}
            img2 = images_metadata[1] if len(images_metadata) > 1 else img1
            id1 = exec_params.get("pre_event_image_id") or img1.get("image_id", "t1")
            id2 = exec_params.get("post_event_image_id") or img2.get("image_id", "t2")
            tool_output = await run_change_detection_tool(id1, id2, query, exec_params)
        
        elif tool_name in ("optical_sar_fusion_tool", "cross_modal_tool"):
            opt = next((img for img in images_metadata if "optical" in img.get("modality", "").lower()), images_metadata[0] if images_metadata else {})
            sar = next((img for img in images_metadata if "sar" in img.get("modality", "").lower()), images_metadata[1] if len(images_metadata) > 1 else opt)
            opt_id = exec_params.get("optical_image_id") or opt.get("image_id", "opt")
            sar_id = exec_params.get("sar_image_id") or sar.get("image_id", "sar")
            tool_output = await run_cross_modal_tool(opt_id, sar_id, query, exec_params)
        
        else:
            target_id = images_metadata[0].get("image_id") if images_metadata else "default_img"
            tool_output = await run_single_image_vqa_tool(target_id, query, exec_params)

        # Natural Language Conversational Synthesis via Gemini
        conversational_answer = await synthesize_response(
            query=query,
            raw_tool_output=tool_output,
            task_type=task_type,
        )

        tool_output["text_response"] = conversational_answer
        tool_output["answer"] = conversational_answer

        return conversational_answer, trace, tool_output

agent_controller = AgenticController()
