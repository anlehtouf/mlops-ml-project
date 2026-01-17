import json
import sys

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
import joblib
import yaml
from sklearn.metrics import classification_report

from src.data import load_dataset


def load_cfg(path: str = "config/train.yaml") -> dict:
    return yaml.safe_load(open(path, "r", encoding="utf-8"))


def main() -> None:
    cfg = load_cfg()
    art_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    model = joblib.load(art_dir / "model.joblib")

    X, y = load_dataset(cfg)
    pred = model.predict(X)

    report = classification_report(y, pred, output_dict=True)
    json.dump(report, open(art_dir / "report.json", "w", encoding="utf-8"), indent=2)

    print("Evaluate OK: artifacts/report.json")


if __name__ == "__main__":
    main()
