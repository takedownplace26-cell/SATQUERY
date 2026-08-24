"""
SatQuery AI - Natural Language Response Synthesizer
Rewrites raw specialist tool outputs into clear, professional,
conversational summaries using Gemini while keeping raw spatial coordinates intact.
"""

import logging
from typing import Dict, Any, Optional
from .gemini_service import gemini_service

logger = logging.getLogger("response_synthesizer")

SYNTHESIZER_SYSTEM_PROMPT = (
    "You are an expert, friendly AI remote sensing and Earth observation satellite assistant. "
    "You are given a user query, the detected task type, and the raw technical output from our geospatial specialist tools. "
    "Your goal is to synthesize a clear, professional, concise, and easy-to-read natural language explanation for the user. "
    "Guidelines:\n"
    "1. Do NOT recite raw coordinate numbers or JSON brackets in the conversational text.\n"
    "2. Describe geographic locations generally (e.g., 'in the central sector', 'along the northern perimeter', 'towards the eastern basin').\n"
    "3. Highlight key evidence clearly with bold headers or clean bullet points when appropriate.\n"
    "4. For change detection, clearly explain what changed from T1 to T2.\n"
    "5. For Optical-SAR fusion, highlight what SAR microwave radar revealed beneath the optical imagery/clouds."
)

async def synthesize_response(
    query: str,
    raw_tool_output: Dict[str, Any],
    task_type: str = "single_image_vqa",
) -> str:
    """
    Synthesizes conversational natural language response via Gemini from raw tool outputs.
    """
    # If Gemini is available, generate natural language synthesis
    if gemini_service.is_available:
        try:
            prompt = (
                f"User Query: {query}\n"
                f"Task Type: {task_type}\n"
                f"Raw Specialist Tool Output: {raw_tool_output}\n\n"
                f"Provide a natural, structured, and informative answer for the user:"
            )
            synthesized = await gemini_service.generate_multimodal_content(
                prompt=prompt,
                system_instruction=SYNTHESIZER_SYSTEM_PROMPT,
                model_name="gemini-2.5-flash",
            )
            if synthesized and len(synthesized.strip()) > 10:
                return synthesized.strip()
        except Exception as e:
            logger.warning(f"Gemini response synthesis error: {e}. Using raw text response.")

    # Fallback to existing text response or structured string
    if "text_response" in raw_tool_output:
        return raw_tool_output["text_response"]
    elif "answer" in raw_tool_output:
        return raw_tool_output["answer"]
    elif "details" in raw_tool_output:
        return raw_tool_output["details"]
    
    return f"Analysis complete for query '{query}'."
