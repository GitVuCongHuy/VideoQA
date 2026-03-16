"""
providers — Abstraction layer cho VLM và LLM (Strategy Pattern).
Hỗ trợ: Gemini API + Local HuggingFace models.
"""
from .base import VLMProvider, LLMProvider
from .gemini_provider import GeminiVLM, GeminiLLM

__all__ = ["VLMProvider", "LLMProvider", "GeminiVLM", "GeminiLLM"]
