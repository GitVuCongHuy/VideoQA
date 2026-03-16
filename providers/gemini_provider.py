"""
providers/gemini_provider.py — Gemini API implementations cho VLM và LLM.
"""
from google import genai
from google.genai import types
from PIL import Image

from .base import VLMProvider, LLMProvider


class GeminiVLM(VLMProvider):
    """Gemini API cho image captioning."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash-lite"):
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def caption(self, image: Image.Image, prompt: str) -> str:
        try:
            resp = self._client.models.generate_content(
                model=self._model,
                contents=[image, prompt],
            )
            return resp.text.strip()
        except Exception as e:
            return f"[VLM Error] {e}"

    def is_ready(self) -> bool:
        return True

    def get_name(self) -> str:
        return f"Gemini API ({self._model})"


class GeminiLLM(LLMProvider):
    """Gemini API cho text generation (event detection, query, summary)."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash-lite"):
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        config = None
        if json_mode:
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        try:
            resp = self._client.models.generate_content(
                model=self._model,
                contents=[prompt],
                config=config,
            )
            return resp.text.strip()
        except Exception as e:
            raise RuntimeError(f"[LLM Error] {e}") from e

    def is_ready(self) -> bool:
        return True

    def get_name(self) -> str:
        return f"Gemini API ({self._model})"

    def validate(self) -> bool:
        """Kiểm tra API key có hoạt động không."""
        try:
            resp = self._client.models.generate_content(
                model=self._model, contents=["test"]
            )
            _ = resp.text
            return True
        except Exception:
            return False
