import os
import logging
from typing import List, Union, Any, Optional
from PIL import Image
from ..config import settings

logger = logging.getLogger("gemini_service")

class GeminiService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self._client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initializes the google-genai client."""
        if not self.api_key:
            self.api_key = os.getenv("GEMINI_API_KEY", "")
        
        if self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
                logger.info("Google GenAI client initialized successfully.")
            except Exception as e:
                logger.warning(f"Could not initialize google-genai client: {e}")
                self._client = None
        else:
            logger.warning("No GEMINI_API_KEY found in settings or environment.")

    @property
    def is_available(self) -> bool:
        return self._client is not None

    async def generate_multimodal_content(
        self,
        prompt: str,
        images: Optional[List[Image.Image]] = None,
        system_instruction: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
    ) -> str:
        """
        Sends multimodal prompt + PIL Images to Gemini 2.5 Flash / 1.5 Flash.
        """
        if not self._client:
            self._initialize_client()
            
        if not self._client:
            raise RuntimeError("Gemini API client is not configured or API key is missing.")

        contents: List[Union[str, Image.Image]] = []
        if images:
            contents.extend(images)
        contents.append(prompt)

        try:
            # Fallback model list compatible with google-genai SDK
            models_to_try = [model_name, "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
            
            for m in models_to_try:
                try:
                    config = {}
                    if system_instruction:
                        config["system_instruction"] = system_instruction
                        
                    response = self._client.models.generate_content(
                        model=m,
                        contents=contents,
                        config=config if config else None,
                    )
                    if response and response.text:
                        return response.text
                except Exception as ex:
                    logger.warning(f"Failed with model {m}: {ex}")
                    continue
                    
            raise RuntimeError("All Gemini model endpoints failed to return a response.")
        except Exception as e:
            logger.error(f"Error in Gemini multimodal generation: {e}")
            raise e

gemini_service = GeminiService()
