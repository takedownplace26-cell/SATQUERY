import time
import uuid
from fastapi import APIRouter, HTTPException
from backend.models.schemas import AgentQueryRequest, AgentQueryResponse
from backend.services.agent_controller import agent_controller
from backend.services.geospatial import IMAGE_METADATA_REGISTRY

router = APIRouter()

@router.post("", response_model=AgentQueryResponse)
async def query_satquery_agent(request: AgentQueryRequest):
    """
    Core SatQuery AI Agentic Reasoning Endpoint:
    1. Retrieves metadata for all requested raster image IDs.
    2. Runs dynamic intent classification and selects specialist tool.
    3. Executes specialist tool inference.
    4. Synthesizes conversational explanation via Gemini.
    5. Returns answer, auditable ExecutionTrace, spatial features, and latency.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    t_start = time.time()
    
    # Retrieve metadata for requested image_ids from in-memory registry or presets
    images_metadata = []
    for img_id in request.image_ids:
        if img_id in IMAGE_METADATA_REGISTRY:
            images_metadata.append(IMAGE_METADATA_REGISTRY[img_id])
        else:
            images_metadata.append({
                "image_id": img_id,
                "filename": f"{img_id}.tif",
                "modality": "Optical" if "opt" in img_id.lower() or "delhi" in img_id.lower() or "sf" in img_id.lower() else "SAR" if "sar" in img_id.lower() or "assam" in img_id.lower() else "Unknown",
                "crs": "EPSG:4326",
            })

    try:
        answer, trace, tool_output = await agent_controller.route_and_execute_task(
            query=request.query,
            images_metadata=images_metadata,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agentic Controller execution failed: {str(e)}")

    latency_ms = int((time.time() - t_start) * 1000)

    return AgentQueryResponse(
        query_id=str(uuid.uuid4()),
        query=request.query,
        answer=answer,
        trace=trace,
        results=tool_output,
        latency_ms=latency_ms,
    )
