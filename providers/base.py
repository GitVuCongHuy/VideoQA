"""
providers/base.py — Abstract interfaces cho VLM và LLM.
Theo Strategy Pattern + Dependency Inversion Principle (SOLID).
"""
from abc import ABC, abstractmethod
from PIL import Image


class VLMProvider(ABC):
    """Interface cho Vision-Language Model: image → caption."""

    @abstractmethod
    def caption(self, image: Image.Image, prompt: str) -> str:
        """Caption 1 ảnh với prompt cho trước."""
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        """Provider đã sẵn sàng inference chưa."""
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Tên hiển thị của provider."""
        ...


class LLMProvider(ABC):
    """Interface cho Language Model: text → text."""

    @abstractmethod
    def generate(self, prompt: str, json_mode: bool = False) -> str:
        """Sinh text từ prompt. json_mode=True yêu cầu output JSON."""
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        ...

    @abstractmethod
    def get_name(self) -> str:
        ...
