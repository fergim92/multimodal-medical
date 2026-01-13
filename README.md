# Multimodal Medical Image Analysis

Vision-language system for medical image understanding and automated radiology report generation.

## Overview

This system combines vision AI with medical knowledge for image analysis:

```
MEDICAL IMAGE → [PREPROCESS] → [VISION AI] → [ANALYSIS] → REPORT
                     ↓              ↓             ↓
                 Resize/Format   GPT-4V      Structured
                                            Findings
```

## Features

### Image Analysis
- GPT-4V integration for image understanding
- Automatic modality detection (X-ray, CT, MRI, Ultrasound)
- Structured finding extraction
- Confidence scoring

### Report Generation
- Standardized radiology report format
- Clinical history integration
- Automated recommendations
- Required disclaimers

### Similarity Search
- CLIP-based embedding concept
- Find similar reference cases
- Support differential diagnosis

## Installation

```bash
pip install -r requirements.txt
```

### API Key

```bash
export OPENAI_API_KEY="your-api-key"
```

## Project Structure

```
11-multimodal-medical/
├── main.py                      # Entry point
├── multimodal_medical/
│   ├── __init__.py             # Package exports
│   ├── config.py               # MultimodalConfig
│   ├── models.py               # MedicalImage, AnalysisResult, RadiologyReport
│   ├── preprocessor.py         # ImagePreprocessor
│   ├── analyzer.py             # MedicalVisionAnalyzer
│   ├── report_generator.py     # RadiologyReportGenerator
│   └── similarity.py           # MedicalImageSimilarity
├── requirements.txt
└── README.md
```

## Usage

### Quick Demo

```bash
python main.py
```

### Analyze Image

```python
from multimodal_medical import MedicalVisionAnalyzer

analyzer = MedicalVisionAnalyzer()

result = analyzer.analyze_image(
    "chest_xray.jpg",
    clinical_context="Patient with chronic cough"
)

print(f"Modality: {result.modality_detected}")
print(f"Impression: {result.impression}")
print(f"Confidence: {result.confidence}")
```

### Generate Report

```python
from multimodal_medical import RadiologyReportGenerator

report_gen = RadiologyReportGenerator()

report = report_gen.generate_report(
    result,
    patient_id="P-12345",
    clinical_history="45yo with 2-week cough"
)

print(report_gen.format_report(report))
```

### Similarity Search

```python
from multimodal_medical import MedicalImageSimilarity

db = MedicalImageSimilarity()

# Add reference images
db.add_image("normal_chest_001", metadata={"diagnosis": "Normal"})
db.add_image("pneumonia_001", metadata={"diagnosis": "Pneumonia"})

# Find similar cases
similar = db.find_similar(query_embedding, top_k=5)
for match in similar:
    print(f"{match['image_id']}: {match['similarity']:.3f}")
```

## Analysis Output

### AnalysisResult Fields

| Field | Description |
|-------|-------------|
| `findings` | List of structured findings |
| `impression` | Summary statement |
| `recommendations` | Follow-up suggestions |
| `confidence` | 0.0-1.0 confidence score |
| `modality_detected` | X-ray, CT, MRI, etc. |
| `body_region_detected` | Anatomical region |

### Report Format

```
================================================================================
                         RADIOLOGY REPORT
================================================================================
PATIENT ID:      P-12345
STUDY DATE:      2024-01-15
MODALITY:        X-ray
BODY REGION:     Chest

FINDINGS:
1. Lungs: Clear lung fields bilaterally
2. Heart: Normal cardiac silhouette

IMPRESSION:
Normal chest radiograph.

DISCLAIMER:
This report is AI-generated and requires verification.
================================================================================
```

## Production Considerations

- **HIPAA Compliance**: Handle PHI appropriately
- **Model Validation**: Validate on medical datasets
- **Radiologist Review**: AI assists, not replaces
- **Audit Logging**: Track all analyses

## Supported Modalities

- X-ray / Radiograph
- CT (Computed Tomography)
- MRI (Magnetic Resonance Imaging)
- Ultrasound
- Mammography

## License

MIT License
