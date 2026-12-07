"""Build demo/index.html, a self-contained results page, from the files in reports/ and figures/.

Usage: python -m scripts.build_demo

Every number on the page comes from the repository's result files. When the team has run the
final evaluation, save it as reports/final_test_results.csv with the columns
model, accuracy, macro_precision, macro_recall, macro_f1 (percentages) and rebuild.
"""

import base64
import io
import json
import re
import subprocess

import pandas as pd
from PIL import Image

from src.data_loader import CLASS_NAMES, split_dataframe
from src.paths import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
FIGURES = PROJECT_ROOT / "figures"
TEMPLATE = PROJECT_ROOT / "demo" / "template.html"
OUTPUT = PROJECT_ROOT / "demo" / "index.html"
DURATION = 4.0

# Section 3 of notebooks/spectrogram_analysis.ipynb (same linear baseline on both representations).
REPRESENTATIONS = [
    {"name": "STFT", "bins": 1025, "frames": 173, "features": 2050, "acc": 45.8, "f1": 46.9, "fit": 1.73},
    {"name": "Log-Mel", "bins": 128, "frames": 173, "features": 256, "acc": 45.7, "f1": 48.1, "fit": 0.12},
]

EXPERIMENT_LABELS = {
    "baseline": "Original baseline", "lr_low": "Learning rate 0.0001", "lr_high": "Learning rate 0.003",
    "batch_16": "Batch size 16", "batch_64": "Batch size 64", "blocks_3": "Three conv blocks",
    "filters_16": "Base filters 16", "convs_1": "One conv per block", "dropout_05": "Dropout 0.5",
    "adamw": "AdamW", "weight_decay": "Adam + weight decay", "early_stopping": "Early stopping, 50 epochs",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classes():
    meta = pd.read_csv(PROJECT_ROOT / "metadata" / "UrbanSound8K.csv")
    seconds = (meta["end"] - meta["start"]).clip(upper=DURATION)
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        mask = meta["classID"] == c
        rows.append({
            "name": name,
            "count": int(mask.sum()),
            "mean_s": round(float(seconds[mask].mean()), 2),
            "short": round(float((seconds[mask] < DURATION - 0.01).mean()) * 100, 1),
        })
    splits = {s: len(split_dataframe(meta, s)) for s in ("train", "validation", "test")}
    return rows, splits, len(meta)


def cnn_summary():
    text = (REPORTS / "custom_cnn_summary.txt").read_text(encoding="utf-8")
    blocks = {}
    for line in text.splitlines():
        m = re.match(r"features\.(\d+)\.\d+\s+(\w+)\s+(\(.*?\))\s+([\d,]+)", line)
        if m:
            b = blocks.setdefault(int(m.group(1)), {"params": 0})
            b["params"] += int(m.group(4).replace(",", ""))
            b["shape"] = m.group(3)
    head = sum(int(m.group(1).replace(",", "")) for m in re.finditer(r"classifier\.\d+\s+Linear\s+\(.*?\)\s+([\d,]+)", text))
    total = int(re.search(r"Total parameters:\s+([\d,]+)", text).group(1).replace(",", ""))
    return {"blocks": [blocks[k] for k in sorted(blocks)], "head": head, "total": total}


def training():
    exp = pd.read_csv(REPORTS / "experiments.csv")
    experiments = [{
        "key": r.experiment, "label": EXPERIMENT_LABELS.get(r.experiment, r.experiment),
        "val": round(r.best_val_accuracy, 2), "train": round(r.train_accuracy, 2), "epoch": int(r.best_epoch),
    } for r in exp.itertuples()]
    hist = pd.read_csv(REPORTS / "early_stopping" / "training_history.csv")
    curves = {c: [round(float(v), 4) for v in hist[c]] for c in
              ("epoch", "train_accuracy", "val_accuracy", "train_loss", "val_loss")}
    return experiments, curves


def ckpt_mib(name):
    path = PROJECT_ROOT / "checkpoints" / name
    return path.stat().st_size / 2 ** 20 if path.is_file() else None


def models():
    base = read_json(REPORTS / "member4" / "baseline_reference.json")
    image = pd.read_csv(REPORTS / "member4" / "model_comparison.csv").set_index("name")
    audio = pd.read_csv(REPORTS / "member4_audio" / "model_comparison.csv").set_index("name")
    bench = pd.read_csv(REPORTS / "member4" / "final_benchmark.csv").set_index("run")
    ens = pd.read_csv(REPORTS / "member4_ast" / "final_ensemble_comparison.csv").set_index("name")

    out = [{
        "key": "custom", "name": "Custom CNN", "family": "Custom", "stage": "trained from scratch",
        "acc": base["accuracy"], "f1": base["macro_f1"], "params": base["parameters"],
        "macs": base["estimated_macs"], "latency": base["latency_ms"],
        "mib": ckpt_mib("best_cnn.pth"), "train_min": base["training_seconds_reported"] / 60,
    }]
    picks = [
        ("resnet18", "ResNet18", "ImageNet", "resnet18_repeat_full_2024", image),
        ("mobilenet", "MobileNetV2", "ImageNet", "mobilenet_v2_opt_mixup", image),
        ("efficientnet", "EfficientNet-B0", "ImageNet", "efficientnet_b0_partial", image),
        ("densenet", "DenseNet121", "ImageNet", "densenet121_partial", image),
        ("mn20", "EfficientAT MN20", "AudioSet", "mn20_as_confirm_123_1_partial", audio),
        ("mn10", "EfficientAT MN10", "AudioSet", "mn10_as_partial", audio),
    ]
    for key, name, family, run, table in picks:
        r, b = table.loc[run], bench.loc[run]
        out.append({
            "key": key, "name": name, "family": family, "stage": f"{r['stage']} fine-tuning",
            "acc": r["accuracy"], "f1": r["macro_f1"], "params": int(b["parameters"]),
            "macs": int(b["estimated_macs"]), "latency": b["latency_ms"], "mib": b["checkpoint_mib"],
            "train_min": r["training_seconds"] / 60,
        })
    e = ens.loc["cnn_ast_frozen_equal"]
    out.append({"key": "ensemble", "name": "EfficientAT + AST ensemble", "family": "AudioSet", "stage": "ensemble of fine-tuned CNNs and frozen AST",
                "acc": e["accuracy"], "f1": e["macro_f1"], "params": None, "macs": None,
                "latency": None, "mib": None, "train_min": None})
    for m in out:
        for k, v in list(m.items()):
            if isinstance(v, float):
                m[k] = round(v, 3)
    return out


def stages():
    image = pd.read_csv(REPORTS / "member4" / "model_comparison.csv")
    image = image[image["seed"] == 42]
    rows = []
    for arch, name in [("resnet18", "ResNet18"), ("mobilenet_v2", "MobileNetV2"),
                       ("efficientnet_b0", "EfficientNet-B0"), ("densenet121", "DenseNet121")]:
        row = {"name": name}
        for stage in ("frozen", "partial", "full"):
            sub = image[(image["arch"] == arch) & (image["stage"] == stage)]
            row[stage] = round(float(sub["accuracy"].max()), 2) if len(sub) else None
        rows.append(row)
    seeds = pd.read_csv(REPORTS / "member4" / "seed_statistics.csv", index_col=0)
    return rows, {"mean": round(seeds.loc["mean", "accuracy"], 2), "std": round(seeds.loc["std", "accuracy"], 2)}


def per_class():
    files = {
        "resnet18": ("member4/resnet18_repeat_full_2024", "ResNet18"),
        "mobilenet": ("member4/mobilenet_v2_opt_mixup", "MobileNetV2"),
        "mn20": ("member4_audio/mn20_as_confirm_123_1_partial", "EfficientAT MN20"),
        "ensemble": ("member4_ast/selected", "EfficientAT + AST ensemble"),
    }
    out = {}
    for key, (stem, name) in files.items():
        metrics = pd.read_csv(REPORTS / f"{stem}_class_metrics.csv", index_col=0).loc[CLASS_NAMES]
        confusion = pd.read_csv(REPORTS / f"{stem}_confusion.csv", index_col=0).loc[CLASS_NAMES, CLASS_NAMES]
        out[key] = {
            "name": name,
            "f1": [round(v * 100, 1) for v in metrics["f1-score"]],
            "precision": [round(v * 100, 1) for v in metrics["precision"]],
            "recall": [round(v * 100, 1) for v in metrics["recall"]],
            "confusion": confusion.astype(int).values.tolist(),
        }
    return out


def final_test():
    path = REPORTS / "final_test_results.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path).round(2).to_dict("records")


def image_uri(name, width=1400):
    img = Image.open(FIGURES / name).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=82)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    class_rows, splits, clips = classes()
    experiments, curves = training()
    stage_rows, seed_stats = stages()
    data = {
        "commit": commit(), "clips": clips, "classes": class_rows, "splits": splits,
        "representations": REPRESENTATIONS, "cnn": cnn_summary(), "experiments": experiments,
        "curves": curves, "models": models(), "stages": stage_rows, "seeds": seed_stats,
        "perclass": per_class(), "test": final_test(),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__DEMO_DATA__", payload)
    html = html.replace("__IMG_CLASS_MEANS__", image_uri("class_mean_logmel.png"))
    html = html.replace("__IMG_STFT_VS_LOGMEL__", image_uri("stft_vs_logmel.png", 1200))
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Demo written to {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
