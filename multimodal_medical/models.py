"""Data models for multimodal medical analysis."""

import os
import base64
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class MedicalImage:
    """Represents a medical image for analysis."""
    image_id: str
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    modality: str = "unknown"
    body_region: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def get_base64(self) -> str:
        """Get base64 encoded image."""
        if self.image_base64:
            return self.image_base64

        if self.image_path and os.path.exists(self.image_path):
            with open(self.image_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

        return ""


@dataclass
class AnalysisResult:
    """Result from medical image analysis."""
    image_id: str
    findings: list[dict]
    impression: str
    recommendations: list[str]
    confidence: float
    modality_detected: str
    body_region_detected: str
    raw_analysis: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    disclaimer: str = "This analysis is AI-generated and should not replace professional medical interpretation."


@dataclass
class RadiologyReport:
    """Structured radiology report."""
    patient_id: str
    study_date: str
    modality: str
    body_region: str
    clinical_history: str
    technique: str
    findings: str
    impression: str
    recommendations: str
    signature: str = "AI-Assisted Analysis"
    disclaimer: str = "This report is AI-generated and requires verification by a qualified radiologist."
