# mlops-ml-project (baseline)

Mini-projet MLOps/ML (baseline reproductible) : lecture YAML -> entraînement -> évaluation -> artefacts.

## Installation
```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Entraînement (génère les artefacts)
```bash
python scripts/train.py
```

## Évaluation (génère report.json)
```bash
python scripts/evaluate.py
```

## Artefacts
- artifacts/model.joblib
- artifacts/metrics.json
- artifacts/confusion_matrix.png
- artifacts/report.json
