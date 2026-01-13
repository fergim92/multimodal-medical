"""Configuration for multimodal medical analysis."""

import os
from dataclasses import dataclass, field


@dataclass
class MultimodalConfig:
    """Configuration for multimodal analysis."""
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    vision_model: str = "gpt-4o"
    text_model: str = "llama-3.1-8b-instant"
    max_tokens: int = 1024
    temperature: float = 0.3

    max_image_size: int = 2048
    supported_formats: tuple = (".jpg", ".jpeg", ".png", ".gif", ".webp")
