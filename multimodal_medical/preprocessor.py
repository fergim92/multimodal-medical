"""Image preprocessing for medical analysis."""

import base64
from typing import Optional

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from .config import MultimodalConfig


class ImagePreprocessor:
    """Prepares medical images for analysis."""

    def __init__(self, config: MultimodalConfig):
        self.config = config

    def preprocess(self, image_path: str) -> Optional[str]:
        """Preprocess image and return base64."""
        if not HAS_PIL:
            with open(image_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

        try:
            img = Image.open(image_path)

            if img.mode in ('RGBA', 'P'):
                img = img.convert('RGB')

            if max(img.size) > self.config.max_image_size:
                ratio = self.config.max_image_size / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            import io
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None

    def detect_modality(self, image_path: str) -> str:
        """Attempt to detect imaging modality from filename/metadata."""
        path_lower = image_path.lower()

        if any(x in path_lower for x in ["xray", "x-ray", "radiograph"]):
            return "X-ray"
        elif any(x in path_lower for x in ["ct", "computed"]):
            return "CT"
        elif any(x in path_lower for x in ["mri", "magnetic"]):
            return "MRI"
        elif any(x in path_lower for x in ["ultrasound", "sono", "echo"]):
            return "Ultrasound"
        elif any(x in path_lower for x in ["mammo"]):
            return "Mammography"

        return "Unknown"
