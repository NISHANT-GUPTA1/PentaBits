# AI-Powered Embryo Viability Analysis System

## Overview

This system provides an end-to-end solution for predicting embryo viability in IVF procedures using Google Cloud Vertex AI. It combines computer vision and tabular models to analyze both temporal (time-lapse) and static embryo images.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Data Sources                                │
├─────────────────────────────────────────────────────────────────┤
│  1. Time-lapse Dataset (F-15: frames every 15 min)              │
│  2. Static Embryo Images (single frame, labeled good/not good)  │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│              Preprocessing Pipeline                              │
├─────────────────────────────────────────────────────────────────┤
│  • Image normalization and quality control                       │
│  • Frame extraction and temporal alignment                       │
│  • Morphological feature extraction                              │
│  • Embryo-level aggregation                                      │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│              Google Cloud Storage                                │
├─────────────────────────────────────────────────────────────────┤
│  gs://[bucket]/embryo-data/                                      │
│    ├── vision_training/                                          │
│    │   ├── images/                                               │
│    │   └── vision_train.csv                                      │
│    ├── tabular_training/                                         │
│    │   └── tabular_train.csv                                     │
│    └── inference/                                                │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│              Vertex AI Training                                  │
├─────────────────────────────────────────────────────────────────┤
│  Stage 1: AutoML Vision Model                                    │
│    • Extract visual features from embryo images                  │
│    • Learn morphological patterns                                │
│    • Generate embeddings for tabular model                       │
│                                                                   │
│  Stage 2: AutoML Tabular Model                                   │
│    • Combine visual features + temporal metadata                 │
│    • Predict viability score (0-1)                               │
│    • Binary classification: viable/non-viable                    │
└────────────────┬────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│         Evaluation & Deployment                                  │
├─────────────────────────────────────────────────────────────────┤
│  • Clinical metrics: Sensitivity, Specificity, AUC               │
│  • Embryo ranking by predicted viability                         │
│  • Grad-CAM explainability                                       │
│  • Model deployment to endpoint                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Medical AI Best Practices

### 1. **Data Quality & Privacy**
- HIPAA compliance: De-identify all patient data
- Use secure GCS buckets with encryption at rest and in transit
- Implement audit logging for all data access
- Maintain data provenance and versioning

### 2. **Clinical Validation**
- Stratified train/val/test splits by clinic and patient
- Temporal validation: Train on older data, test on newer
- External validation on data from different clinics
- Report confidence intervals and statistical significance

### 3. **Model Evaluation Metrics**
- **Primary**: AUC-ROC (discrimination ability)
- **Secondary**: Sensitivity, Specificity, PPV, NPV
- **Calibration**: Brier score, calibration plots
- **Clinical utility**: Decision curve analysis

### 4. **Explainability & Trust**
- Grad-CAM visualizations for morphological insights
- Feature importance analysis
- Clinical interpretability over pure performance
- Fail-safe mechanisms for uncertain predictions

### 5. **Regulatory Compliance**
- FDA 21 CFR Part 11 for electronic records
- ISO 13485 for medical devices
- Document model development, validation, and deployment
- Version control for reproducibility

## Dataset Specifications

### Time-lapse Dataset
- **Format**: Image sequences (TIFF, PNG, or JPG)
- **Temporal resolution**: 1 frame every 15 minutes (F-15)
- **Duration**: Typically 5-6 days (480-576 frames per embryo)
- **Labels**: Embryo-level (viable/non-viable, implantation success, live birth)
- **Metadata**: Patient age, fertilization method, cycle number

### Static Image Dataset
- **Format**: Single images (TIFF, PNG, or JPG)
- **Stage**: Typically Day 5 blastocyst images
- **Labels**: Binary (good/not good)
- **Use case**: Transfer learning and augmentation

## Prerequisites

```bash
# Python 3.9+
pip install -r requirements.txt

# Google Cloud SDK
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
```

## Project Structure

```
EmbryoAnalyser/
├── config/
│   ├── config.yaml              # Global configuration
│   └── vertex_ai_config.yaml    # Vertex AI settings
├── data/
│   ├── raw/                     # Original datasets
│   │   ├── timelapse/
│   │   └── static/
│   ├── processed/               # Preprocessed data
│   └── splits/                  # Train/val/test splits
├── src/
│   ├── preprocessing/
│   │   ├── image_processor.py   # Image preprocessing
│   │   ├── feature_extractor.py # Morphological features
│   │   └── temporal_aggregator.py # Time-series aggregation
│   ├── gcs/
│   │   ├── uploader.py          # GCS upload utilities
│   │   └── dataset_creator.py   # Create CSV manifests
│   ├── training/
│   │   ├── vision_trainer.py    # AutoML Vision training
│   │   ├── tabular_trainer.py   # AutoML Tabular training
│   │   └── pipeline_orchestrator.py # Full pipeline
│   ├── inference/
│   │   ├── predictor.py         # Model inference
│   │   └── ranker.py            # Embryo ranking
│   ├── explainability/
│   │   └── gradcam.py           # Grad-CAM implementation
│   └── evaluation/
│       ├── metrics.py           # Clinical metrics
│       └── visualizer.py        # Results visualization
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
├── scripts/
│   ├── setup_gcs.sh             # Create GCS buckets
│   ├── preprocess_data.py       # Run preprocessing
│   ├── train_models.py          # Train both models
│   └── deploy_model.py          # Deploy to endpoint
├── tests/
│   └── test_*.py                # Unit tests
├── requirements.txt
└── README.md
```

## Quick Start

### Step 1: Configure

```bash
# Edit configuration
cp config/config.yaml.example config/config.yaml
# Update with your GCP project ID, bucket name, etc.
```

### Step 2: Preprocess Data

```bash
python scripts/preprocess_data.py \
  --timelapse-dir data/raw/timelapse \
  --static-dir data/raw/static \
  --output-dir data/processed
```

### Step 3: Upload to GCS

```bash
python -m src.gcs.uploader \
  --local-dir data/processed \
  --bucket-name gs://your-embryo-bucket \
  --create-manifests
```

### Step 4: Train Models

```bash
# Stage 1: Train Vision Model
python -m src.training.vision_trainer \
  --csv-path gs://your-embryo-bucket/embryo-data/vision_train.csv \
  --budget-hours 10

# Stage 2: Train Tabular Model (after Stage 1 completes)
python -m src.training.tabular_trainer \
  --csv-path gs://your-embryo-bucket/embryo-data/tabular_train.csv \
  --budget-hours 8
```

### Step 5: Evaluate & Deploy

```bash
# Evaluate models
python -m src.evaluation.metrics \
  --test-csv data/splits/test.csv \
  --vision-model projects/.../models/... \
  --tabular-model projects/.../models/...

# Deploy to endpoint
python scripts/deploy_model.py \
  --model-id YOUR_MODEL_ID \
  --endpoint-name embryo-viability-endpoint
```

### Step 6: Inference

```python
from src.inference.predictor import EmbryoPredictor

predictor = EmbryoPredictor(
    vision_endpoint="projects/.../endpoints/...",
    tabular_endpoint="projects/.../endpoints/..."
)

# Predict viability for a single embryo
result = predictor.predict(
    embryo_images=["path/to/embryo_001_frame_*.png"],
    metadata={"patient_age": 32, "cycle_num": 1}
)

print(f"Viability Score: {result['score']:.3f}")
print(f"Rank: {result['rank']}/10")

# Generate Grad-CAM explanation
gradcam = predictor.explain(result)
```

## CSV Schema

### Vision Training CSV (`vision_train.csv`)

Required columns for AutoML Vision:
- `image_gcs_uri`: Full GCS path (gs://bucket/path/image.png)
- `label`: Class label (good, not_good)
- `split`: train, validation, or test

Example:
```csv
image_gcs_uri,label,split
gs://embryo-bucket/images/embryo_001_day5.png,good,train
gs://embryo-bucket/images/embryo_002_day5.png,not_good,train
gs://embryo-bucket/images/embryo_003_day5.png,good,validation
```

### Tabular Training CSV (`tabular_train.csv`)

Required columns:
- `embryo_id`: Unique identifier
- `viability_label`: Target (viable, non_viable)
- Visual features (from Vision model):
  - `vision_embedding_*`: 1280-dimensional embedding
  - `vision_confidence`: Model confidence
- Temporal features:
  - `time_to_2cell`, `time_to_4cell`, `time_to_8cell`: Hours
  - `time_to_morula`, `time_to_blastocyst`: Hours
  - `fragmentation_score`: 0-4 scale
  - `symmetry_score`: 0-4 scale
  - `expansion_rate`: Pixels per hour
- Metadata:
  - `patient_age`: Years
  - `bmi`: kg/m²
  - `amh_level`: ng/mL
  - `fertilization_method`: IVF, ICSI
  - `cycle_number`: Integer
  - `day_of_analysis`: 3, 5, or 6
- `split`: train, validation, test

Example:
```csv
embryo_id,viability_label,vision_confidence,time_to_2cell,patient_age,fertilization_method,split
E001,viable,0.87,26.5,32,ICSI,train
E002,non_viable,0.65,32.1,38,IVF,train
E003,viable,0.92,25.0,29,ICSI,validation
```

## GCS Structure

```
gs://your-embryo-bucket/
├── embryo-data/
│   ├── vision_training/
│   │   ├── images/
│   │   │   ├── embryo_001_day5.png
│   │   │   ├── embryo_002_day5.png
│   │   │   └── ...
│   │   └── vision_train.csv
│   ├── tabular_training/
│   │   └── tabular_train.csv
│   ├── inference/
│   │   ├── new_embryos/
│   │   └── predictions/
│   └── models/
│       ├── vision_model_v1/
│       └── tabular_model_v1/
└── logs/
    └── training_logs/
```

## Evaluation Strategy

### Cross-Validation
- **Stratified K-Fold** (K=5) by viability label
- **Patient-level splitting**: All embryos from same patient in same fold
- **Clinic-level validation**: If multi-center data available

### Metrics

```python
# Binary Classification Metrics
- Accuracy: (TP + TN) / Total
- Sensitivity (Recall): TP / (TP + FN)  # Critical for IVF
- Specificity: TN / (TN + FP)
- Precision (PPV): TP / (TP + FP)
- F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
- AUC-ROC: Area under ROC curve
- AUC-PR: Area under Precision-Recall curve

# Calibration
- Brier Score: Mean squared error of probabilities
- Expected Calibration Error (ECE)

# Clinical Utility
- Decision Curve Analysis
- Net Benefit at different thresholds
```

### Statistical Testing
- McNemar's test for comparing with baseline
- Bootstrap confidence intervals (1000 iterations)
- Permutation tests for feature importance

## Deployment Architecture

### Online Inference (Real-time)
```
Client → Cloud Load Balancer → Vertex AI Endpoint → Model Prediction
                                      ↓
                                  Cloud Logging
                                      ↓
                                 BigQuery (Analytics)
```

### Batch Inference (Large cohorts)
```
Cloud Storage (Batch files) → Vertex AI Batch Prediction → Results to GCS
                                      ↓
                                Cloud Functions (Post-processing)
                                      ↓
                                 Database/Dashboard
```

## Monitoring & Maintenance

### Model Monitoring
- **Data drift detection**: Distribution shifts in input features
- **Prediction drift**: Changes in prediction distributions
- **Performance monitoring**: Track metrics on recent predictions
- **Fairness audits**: Check for bias across patient demographics

### Retraining Strategy
- Quarterly retraining with new data
- Trigger retraining if performance degrades >5%
- A/B testing for new model versions
- Shadow deployment before full rollout

## Security & Compliance

- All data encrypted (AES-256)
- VPC Service Controls for Vertex AI
- Cloud IAM for access control
- Audit logs for all API calls
- PHI de-identification before processing
- Regular security audits

## Cost Estimation

### Training (One-time per model)
- AutoML Vision: ~$3-5 per training hour × 10 hours = $30-50
- AutoML Tabular: ~$2-3 per training hour × 8 hours = $16-24
- **Total training**: ~$50-75

### Inference
- Online prediction: ~$0.05 per 1000 predictions
- Batch prediction: ~$0.02 per 1000 predictions
- **Monthly (1000 predictions)**: ~$0.05-0.10

### Storage
- GCS Standard: $0.020 per GB/month
- **Typical dataset (100GB)**: ~$2/month

## References

### Clinical Literature
1. Meseguer et al. (2011) - Time-lapse imaging and embryo selection
2. ESHRE consensus (2020) - Time-lapse systems in ART
3. Pribenszky et al. (2010) - Prediction models in IVF
4. Bormann et al. (2020) - AI in embryo selection

### Technical Resources
- [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [AutoML Vision](https://cloud.google.com/vertex-ai/docs/training/automl-api)
- [AutoML Tabular](https://cloud.google.com/vertex-ai/docs/tabular-data/overview)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)

## Support & Contributing

For issues, questions, or contributions, please contact the development team or create an issue in the repository.

## License

This system is for research and clinical use under appropriate institutional approvals and regulatory compliance.

---

**Disclaimer**: This system is intended to assist, not replace, clinical decision-making. All embryo transfer decisions should be made by qualified healthcare professionals considering the complete clinical context.
