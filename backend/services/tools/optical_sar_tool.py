"""
SatQuery AI - Optical + SAR Tool Wrapper
"""

from .cross_modal_tool import run_cross_modal_tool

async def run_optical_sar_tool(*args, **kwargs):
    return await run_cross_modal_tool(*args, **kwargs)
