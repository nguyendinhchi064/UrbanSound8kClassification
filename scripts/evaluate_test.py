"""Final evaluation of the frozen checkpoints on the held-out test fold (fold 10).

Usage:
    python -m scripts.evaluate_test --check     # loads every model and re-checks fold 9 only
    python -m scripts.evaluate_test             # the one-time fold 10 evaluation

The run first replays each checkpoint on validation fold 9 and stops if a model does not
reproduce its recorded validation accuracy, so a broken checkpoint never reaches the test fold.
Results go to reports/final_test_results.csv and reports/final_test/. An existing result is not
overwritten unless --overwrite is given: fold 10 is meant to be evaluated once.
"""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from scripts.predict_transfer import load_transfer_checkpoint
from src.data_loader import CLASS_NAMES
from src.datasets import SpectrogramDataset
from src.features import load_feature_cache
from src.model import UrbanSoundCNN
from src.paths import PROJECT_ROOT
from src.training import get_device

CANDIDATES = [
    ("Custom CNN", "custom", "checkpoints/best_cnn.pth"),
    ("ResNet18", "transfer", "checkpoints/best_transfer_resnet18.pth"),
    ("MobileNetV2", "transfer", "checkpoints/best_transfer_mobilenet_v2.pth"),
]
RESULTS = PROJECT_ROOT / "reports" / "final_test_results.csv"
OUT_DIR = PROJECT_ROOT / "reports" / "final_test"
TOLERANCE = 0.5  # percentage points (4 of 816 clips) allowed between recorded and replayed accuracy


def load_model(kind, path, device):
    if kind == "custom":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = UrbanSoundCNN(**ckpt["model_config"])
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return model.to(device).eval(), float(ckpt["val_accuracy"])
    model, _ = load_transfer_checkpoint(path, device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return model, float(ckpt["metrics"]["accuracy"])


def predict(model, split, device, batch_size):
    dataset = SpectrogramDataset(split)
    y_true, y_pred = [], []
    with torch.inference_mode():
        for x, y in DataLoader(dataset, batch_size=batch_size):
            y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
            y_true.extend(y.tolist())
    return dataset, np.array(y_true), np.array(y_pred)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(10), average="macro", zero_division=0)
    return {"accuracy": 100 * accuracy_score(y_true, y_pred),
            "macro_precision": 100 * p, "macro_recall": 100 * r, "macro_f1": 100 * f}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="validation fold 9 only; never touches fold 10")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing final result")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not args.check and RESULTS.exists() and not args.overwrite:
        raise SystemExit(f"{RESULTS} already exists. Fold 10 should be evaluated once; use --overwrite only "
                         "if the team agreed to rerun the same frozen checkpoints.")

    device = get_device()
    print(f"Device: {device}")
    models = []
    for name, kind, rel in CANDIDATES:
        path = PROJECT_ROOT / rel
        model, recorded = load_model(kind, path, device)
        _, y, pred = predict(model, "validation", device, args.batch_size)
        replay = 100 * accuracy_score(y, pred)
        status = "OK" if abs(replay - recorded) <= TOLERANCE else "MISMATCH"
        print(f"{name:12s} validation: recorded {recorded:.2f}%, replayed {replay:.2f}%  {status}")
        if status != "OK":
            raise SystemExit(f"{name} does not reproduce its validation accuracy; fix this before using fold 10.")
        models.append((name, path, model, replay))

    if args.check:
        print("All checkpoints load and reproduce fold 9. Fold 10 was not used.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, index = load_feature_cache()
    rows, info = [], {"date": datetime.now().isoformat(timespec="seconds"), "commit": commit(),
                      "device": str(device), "python": platform.python_version(), "torch": torch.__version__,
                      "sklearn": sklearn.__version__, "class_order": CLASS_NAMES, "models": {}}
    for name, path, model, val_acc in models:
        dataset, y, pred = predict(model, "test", device, args.batch_size)
        assert len(y) == 837, f"expected 837 test clips, got {len(y)}"
        m = metrics(y, pred)
        rows.append({"model": name, **{k: round(v, 2) for k, v in m.items()}, "validation_accuracy": round(val_acc, 2)})
        stem = name.lower().replace(" ", "_")
        pd.DataFrame({"slice_file_name": index.loc[dataset.rows, "slice_file_name"].to_numpy(), "true": [CLASS_NAMES[i] for i in y], "predicted": [CLASS_NAMES[i] for i in pred]}) \
            .to_csv(OUT_DIR / f"{stem}_predictions.csv", index=False)
        pd.DataFrame(confusion_matrix(y, pred, labels=range(10)), index=CLASS_NAMES, columns=CLASS_NAMES) \
            .to_csv(OUT_DIR / f"{stem}_confusion.csv")
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(10), zero_division=0)
        pd.DataFrame({"precision": p, "recall": r, "f1-score": f, "support": s}, index=CLASS_NAMES) \
            .to_csv(OUT_DIR / f"{stem}_class_metrics.csv")
        info["models"][name] = {"checkpoint": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256(path)}
        print(f"{name:12s} test: accuracy {m['accuracy']:.2f}%, macro F1 {m['macro_f1']:.2f}%")

    pd.DataFrame(rows).to_csv(RESULTS, index=False)
    (OUT_DIR / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS} and details in {OUT_DIR}. Rebuild the demo with: python -m scripts.build_demo")


if __name__ == "__main__":
    main()
