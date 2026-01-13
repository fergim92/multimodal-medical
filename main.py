"""Entry point for the multimodal medical analysis demo."""

from multimodal_medical import (
    MultimodalConfig,
    MedicalVisionAnalyzer,
    RadiologyReportGenerator,
    MedicalImageSimilarity
)


def run_demo():
    """Demonstrate the multimodal medical analysis system."""
    print("=" * 70)
    print("MULTIMODAL MEDICAL IMAGE ANALYSIS - DEMO")
    print("=" * 70)

    config = MultimodalConfig()

    if not config.openai_api_key:
        print("\nOPENAI_API_KEY not set. Running in demo mode with simulated analysis.")
        print("Set the environment variable for real vision analysis:")
        print("  export OPENAI_API_KEY='your-api-key'\n")

    analyzer = MedicalVisionAnalyzer(config)
    report_generator = RadiologyReportGenerator()

    demo_cases = [
        {
            "modality": "X-ray",
            "description": "Chest X-ray for routine examination",
            "clinical_history": "45-year-old patient with chronic cough for 2 weeks"
        },
        {
            "modality": "CT",
            "description": "Head CT for headache evaluation",
            "clinical_history": "62-year-old with sudden onset severe headache"
        }
    ]

    print("-" * 70)
    print("SIMULATED IMAGE ANALYSES")
    print("-" * 70)

    for case in demo_cases:
        print(f"\n{'='*50}")
        print(f"Case: {case['description']}")
        print(f"Clinical History: {case['clinical_history']}")
        print(f"{'='*50}")

        result = analyzer._simulate_analysis(
            f"demo_{case['modality'].lower()}",
            case['modality']
        )

        report = report_generator.generate_report(
            result,
            patient_id="DEMO-001",
            clinical_history=case['clinical_history']
        )

        print(report_generator.format_report(report))

    print("\n" + "=" * 70)
    print("IMAGE SIMILARITY SEARCH CONCEPT")
    print("=" * 70)

    similarity_db = MedicalImageSimilarity()

    demo_images = [
        {"id": "chest_xray_001", "diagnosis": "Normal", "modality": "X-ray"},
        {"id": "chest_xray_002", "diagnosis": "Pneumonia", "modality": "X-ray"},
        {"id": "chest_xray_003", "diagnosis": "Cardiomegaly", "modality": "X-ray"},
        {"id": "ct_head_001", "diagnosis": "Normal", "modality": "CT"},
        {"id": "ct_head_002", "diagnosis": "Stroke", "modality": "CT"},
    ]

    for img in demo_images:
        similarity_db.add_image(img["id"], metadata=img)

    print(f"\nDatabase contains {len(similarity_db.image_database)} reference images")
    print("\nSample similarity search (demo embeddings):")

    query_embedding = similarity_db._placeholder_embedding()
    similar = similarity_db.find_similar(query_embedding, top_k=3)

    for i, result in enumerate(similar, 1):
        print(f"  {i}. {result['image_id']} (similarity: {result['similarity']:.3f})")
        print(f"     Diagnosis: {result['metadata'].get('diagnosis', 'Unknown')}")

    print("\n" + "=" * 70)
    print("SYSTEM CAPABILITIES")
    print("=" * 70)
    print("""
1. VISION-LANGUAGE ANALYSIS
   - GPT-4V or similar for image understanding
   - Structured finding extraction
   - Confidence scoring

2. RADIOLOGY REPORT GENERATION
   - Standardized report format
   - Automatic modality detection
   - Clinical correlation integration

3. IMAGE SIMILARITY SEARCH
   - CLIP-based embeddings (BiomedCLIP in production)
   - Find similar cases in database
   - Support differential diagnosis

4. PRODUCTION CONSIDERATIONS
   - HIPAA compliance for PHI handling
   - Model validation on medical datasets
   - Radiologist-in-the-loop workflows
   - Audit logging for all analyses
    """)

    analyzer.close()


if __name__ == "__main__":
    run_demo()
