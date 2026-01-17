import json
import sys

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import yaml
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data import load_dataset
from src.features import build_numeric_preprocess
from src.model import build_model


def load_cfg(path: str = "config/train.yaml") -> dict:
    return yaml.safe_load(open(path, "r", encoding="utf-8"))


def save_confusion_matrix(y_true, y_pred, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Pred")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    cfg = load_cfg()
    art_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    art_dir.mkdir(exist_ok=True)

    X, y = load_dataset(cfg)

    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=y,
    )

    preprocess = build_numeric_preprocess()
    model = build_model(cfg)

    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro"))

    # Artefacts
    joblib.dump(pipe, art_dir / "model.joblib")
    json.dump({"accuracy": acc, "f1_macro": f1},
              open(art_dir / "metrics.json", "w", encoding="utf-8"),
              indent=2)
    save_confusion_matrix(yte, pred, art_dir / "confusion_matrix.png")

    print("Train OK:", {"accuracy": acc, "f1_macro": f1})


if __name__ == "__main__":
    main()
