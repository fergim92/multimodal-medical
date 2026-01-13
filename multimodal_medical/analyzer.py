"""Medical vision analyzer using vision-language models."""

import json
import hashlib
from typing import Optional, Union

import httpx

from .config import MultimodalConfig
from .models import MedicalImage, AnalysisResult
from .preprocessor import ImagePreprocessor


class MedicalVisionAnalyzer:
    """Analyzes medical images using vision-language models."""

    ANALYSIS_PROMPT = """You are an expert medical imaging AI assistant. Analyze this medical image and provide a detailed assessment.

IMPORTANT: This is for educational/research purposes only. Always emphasize that AI analysis should be verified by qualified medical professionals.

Please analyze the image and provide:

1. **Image Type Detection**: Identify the imaging modality (X-ray, CT, MRI, Ultrasound, etc.) and body region.

2. **Technical Quality**: Comment on image quality, positioning, and any technical limitations.

3. **Findings**: List all observations systematically:
   - Normal findings
   - Abnormal findings (if any)
   - Areas of uncertainty

4. **Impression**: Provide a summary of the most significant findings.

5. **Recommendations**: Suggest any follow-up imaging or clinical correlation needed.

Format your response as a structured JSON:
{
    "modality": "detected modality",
    "body_region": "detected body region",
    "technical_quality": "assessment",
    "findings": [
        {"area": "anatomical area", "observation": "finding", "significance": "normal/abnormal/uncertain"}
    ],
    "impression": "summary statement",
    "recommendations": ["list of recommendations"],
    "confidence": 0.0-1.0,
    "limitations": ["list of analysis limitations"]
}"""

    def __init__(self, config: Optional[MultimodalConfig] = None):
        self.config = config or MultimodalConfig()
        self.preprocessor = ImagePreprocessor(self.config)
        self.client = httpx.Client(timeout=120.0)

    def analyze_image(
        self,
        image: Union[str, MedicalImage],
        clinical_context: Optional[str] = None
    ) -> AnalysisResult:
        """Analyze a medical image."""
        if isinstance(image, str):
            image_path = image
            image_id = hashlib.md5(image.encode()).hexdigest()[:12]
            image_base64 = self.preprocessor.preprocess(image_path)
            detected_modality = self.preprocessor.detect_modality(image_path)
        else:
            image_path = image.image_path
            image_id = image.image_id
            image_base64 = image.get_base64()
            detected_modality = image.modality

        if not image_base64:
            return self._create_error_result(image_id, "Could not process image")

        prompt = self.ANALYSIS_PROMPT
        if clinical_context:
            prompt += f"\n\nClinical Context: {clinical_context}"

        if not self.config.openai_api_key:
            return self._simulate_analysis(image_id, detected_modality)

        try:
            response = self._call_vision_api(image_base64, prompt)
            return self._parse_response(image_id, response)
        except Exception as e:
            return self._create_error_result(image_id, str(e))

    def _call_vision_api(self, image_base64: str, prompt: str) -> dict:
        """Call the vision API."""
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.config.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature
        }

        response = self.client.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload
        )
        response.raise_for_status()

        return response.json()

    def _parse_response(self, image_id: str, response: dict) -> AnalysisResult:
        """Parse API response into AnalysisResult."""
        content = response["choices"][0]["message"]["content"]

        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(content[start:end])
            else:
                data = {}
        except json.JSONDecodeError:
            data = {}

        return AnalysisResult(
            image_id=image_id,
            findings=data.get("findings", []),
            impression=data.get("impression", "Unable to extract impression"),
            recommendations=data.get("recommendations", []),
            confidence=data.get("confidence", 0.5),
            modality_detected=data.get("modality", "Unknown"),
            body_region_detected=data.get("body_region", "Unknown"),
            raw_analysis=content
        )

    def _simulate_analysis(self, image_id: str, modality: str) -> AnalysisResult:
        """Simulate analysis for demo without API key."""
        demo_findings = {
            "X-ray": {
                "findings": [
                    {"area": "Lungs", "observation": "Clear lung fields bilaterally", "significance": "normal"},
                    {"area": "Heart", "observation": "Normal cardiac silhouette", "significance": "normal"},
                    {"area": "Mediastinum", "observation": "Normal mediastinal contours", "significance": "normal"},
                    {"area": "Bones", "observation": "No acute osseous abnormality", "significance": "normal"}
                ],
                "impression": "Normal chest radiograph. No acute cardiopulmonary disease.",
                "recommendations": ["Clinical correlation recommended", "Repeat imaging if symptoms persist"]
            },
            "CT": {
                "findings": [
                    {"area": "Brain parenchyma", "observation": "No acute intracranial hemorrhage", "significance": "normal"},
                    {"area": "Ventricles", "observation": "Normal size and configuration", "significance": "normal"},
                    {"area": "Midline structures", "observation": "No midline shift", "significance": "normal"}
                ],
                "impression": "No acute intracranial abnormality on non-contrast CT.",
                "recommendations": ["MRI with contrast for further evaluation if clinically indicated"]
            },
            "Unknown": {
                "findings": [
                    {"area": "General", "observation": "Image quality adequate for interpretation", "significance": "normal"},
                    {"area": "Primary area", "observation": "No obvious abnormality detected", "significance": "normal"}
                ],
                "impression": "No obvious abnormality detected. Clinical correlation recommended.",
                "recommendations": ["Correlation with clinical findings", "Consider additional imaging if clinically indicated"]
            }
        }

        template = demo_findings.get(modality, demo_findings["Unknown"])

        return AnalysisResult(
            image_id=image_id,
            findings=template["findings"],
            impression=template["impression"],
            recommendations=template["recommendations"],
            confidence=0.75,
            modality_detected=modality,
            body_region_detected="Chest" if modality == "X-ray" else "Head" if modality == "CT" else "Unknown",
            raw_analysis=f"[DEMO MODE] Simulated analysis for {modality} image"
        )

    def _create_error_result(self, image_id: str, error: str) -> AnalysisResult:
        """Create error result."""
        return AnalysisResult(
            image_id=image_id,
            findings=[],
            impression=f"Analysis failed: {error}",
            recommendations=["Retry analysis", "Check image quality"],
            confidence=0.0,
            modality_detected="Unknown",
            body_region_detected="Unknown",
            raw_analysis=f"Error: {error}"
        )

    def close(self):
        """Close HTTP client."""
        self.client.close()
