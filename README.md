# ML Model Evaluation and Deployment Lab

A polished classification lab using the **scikit-learn Breast Cancer dataset** with model comparison, artifact persistence, drift checks, FastAPI serving, and batch prediction.

## Architecture

```mermaid
flowchart TD
    A[Data Loader + Validation] --> B[Train/Validation Split]
    B --> C[Preprocessing]
    C --> D1[Logistic Regression]
    C --> D2[Random Forest]
    D1 --> E[Evaluation + Model Selection]
    D2 --> E
    E --> F[Artifacts + Reports]
    F --> G[FastAPI /predict]
    F --> H[Batch Prediction Script]
    F --> I[Drift Detection]
```

## Project Structure

- `src/data/` data loading and validation
- `src/features/` preprocessing pipeline
- `src/training/` training + model selection
- `src/evaluation/` metrics and plots
- `src/monitoring/` baseline stats and drift checks
- `src/serving/` FastAPI app + inference service
- `src/utils/` local JSON logging helpers
- `scripts/` train and batch inference entrypoints
- `tests/` pytest coverage

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py
pytest
uvicorn src.serving.app:app --reload
```


## Docker

```bash
docker build -t ml-eval-lab .
docker run --rm -p 8000:8000 ml-eval-lab
```

## API

### Health

```bash
curl -s http://127.0.0.1:8000/health
```

### Predict

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "mean_radius": 17.99,
    "mean_texture": 10.38,
    "mean_perimeter": 122.8,
    "mean_area": 1001.0,
    "mean_smoothness": 0.1184,
    "mean_compactness": 0.2776,
    "mean_concavity": 0.3001,
    "mean_concave_points": 0.1471,
    "mean_symmetry": 0.2419,
    "mean_fractal_dimension": 0.07871,
    "radius_error": 1.095,
    "texture_error": 0.9053,
    "perimeter_error": 8.589,
    "area_error": 153.4,
    "smoothness_error": 0.006399,
    "compactness_error": 0.04904,
    "concavity_error": 0.05373,
    "concave_points_error": 0.01587,
    "symmetry_error": 0.03003,
    "fractal_dimension_error": 0.006193,
    "worst_radius": 25.38,
    "worst_texture": 17.33,
    "worst_perimeter": 184.6,
    "worst_area": 2019.0,
    "worst_smoothness": 0.1622,
    "worst_compactness": 0.6656,
    "worst_concavity": 0.7119,
    "worst_concave_points": 0.2654,
    "worst_symmetry": 0.4601,
    "worst_fractal_dimension": 0.1189
  }'
```

## Batch prediction

```bash
python scripts/batch_predict.py --input-csv data/sample_input.csv --output-csv reports/sample_predictions.csv
```

## Metrics Table (validation split, seed=42)

Selection rule: **highest F1, tie-breaker ROC-AUC**. Selected model: **logistic_regression**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| Random Forest | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9937 |

Artifacts and reports are generated under:
- `artifacts/model.joblib`
- `artifacts/preprocessor.joblib`
- `artifacts/baseline_stats.json`
- `reports/metrics.json`
- `reports/classification_report.md`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/run_metadata.json`

## Limitations

- Uses a single built-in dataset (not production traffic).
- Drift check is threshold-based (min/max + z-score), not full statistical drift testing.
- Current API is synchronous and optimized for local lab usage.

## Resume Bullet

- Built an ML evaluation and deployment lab for cancer classification with reproducible training, model selection by F1/ROC-AUC, FastAPI inference, batch scoring, drift alerts, persisted artifacts, and automated pytest coverage.
