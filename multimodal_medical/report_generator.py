"""Radiology report generator."""

from datetime import datetime
from .models import AnalysisResult, RadiologyReport


class RadiologyReportGenerator:
    """Generates structured radiology reports from analysis results."""

    REPORT_TEMPLATE = """
================================================================================
                         RADIOLOGY REPORT
================================================================================

PATIENT ID:      {patient_id}
STUDY DATE:      {study_date}
MODALITY:        {modality}
BODY REGION:     {body_region}

--------------------------------------------------------------------------------
CLINICAL HISTORY:
{clinical_history}

--------------------------------------------------------------------------------
TECHNIQUE:
{technique}

--------------------------------------------------------------------------------
FINDINGS:
{findings}

--------------------------------------------------------------------------------
IMPRESSION:
{impression}

--------------------------------------------------------------------------------
RECOMMENDATIONS:
{recommendations}

--------------------------------------------------------------------------------
{signature}

================================================================================
DISCLAIMER:
{disclaimer}
================================================================================
"""

    def generate_report(
        self,
        analysis: AnalysisResult,
        patient_id: str = "ANONYMOUS",
        clinical_history: str = "Not provided"
    ) -> RadiologyReport:
        """Generate a structured report from analysis."""
        findings_text = ""
        for i, finding in enumerate(analysis.findings, 1):
            area = finding.get("area", "Unknown")
            observation = finding.get("observation", "")
            significance = finding.get("significance", "")
            findings_text += f"{i}. {area}: {observation}"
            if significance and significance != "normal":
                findings_text += f" [{significance.upper()}]"
            findings_text += "\n"

        if not findings_text:
            findings_text = "No specific findings documented."

        recommendations_text = ""
        for i, rec in enumerate(analysis.recommendations, 1):
            recommendations_text += f"{i}. {rec}\n"

        if not recommendations_text:
            recommendations_text = "No specific recommendations."

        technique_map = {
            "X-ray": "Standard PA and lateral chest radiograph obtained.",
            "CT": "Helical CT acquisition with 5mm slice thickness.",
            "MRI": "Multiplanar MRI sequences including T1, T2, and FLAIR.",
            "Ultrasound": "Real-time ultrasound examination performed."
        }
        technique = technique_map.get(analysis.modality_detected, "Standard imaging protocol.")

        return RadiologyReport(
            patient_id=patient_id,
            study_date=datetime.now().strftime("%Y-%m-%d"),
            modality=analysis.modality_detected,
            body_region=analysis.body_region_detected,
            clinical_history=clinical_history,
            technique=technique,
            findings=findings_text.strip(),
            impression=analysis.impression,
            recommendations=recommendations_text.strip()
        )

    def format_report(self, report: RadiologyReport) -> str:
        """Format report as text."""
        return self.REPORT_TEMPLATE.format(
            patient_id=report.patient_id,
            study_date=report.study_date,
            modality=report.modality,
            body_region=report.body_region,
            clinical_history=report.clinical_history,
            technique=report.technique,
            findings=report.findings,
            impression=report.impression,
            recommendations=report.recommendations,
            signature=report.signature,
            disclaimer=report.disclaimer
        )
