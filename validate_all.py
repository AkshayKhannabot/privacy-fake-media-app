# validate_all.py
import sys, os
from pathlib import Path
import csv

# === adjust this path if needed ===
sys.path.append(r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\training")

from inference.local_infer import load_model, predict_image

# Paths
CKPT = r"E:\M.tech Dissertation Project Work\privacy-fake-media-app\training\checkpoints\df-epoch=04-val_loss=0.2608.ckpt"
BASE = Path(r"E:\M.tech Dissertation Project Work\privacy-fake-media-app")
FAKE_DIR = BASE / "data" / "val" / "fake"
REAL_DIR = BASE / "data" / "val" / "real"
OUT_CSV = BASE / "inference_validation_results.csv"

# Load model (only once)
model, device = load_model(CKPT, use_cuda=False)
print("Model loaded.")

# Helper to run predict and return probabilities
def run_predict(img_path):
    out = predict_image(model, device, str(img_path))
    # adjust depending on your predict_image return format
    # expecting dict with 'fake_prob' and 'real_prob'
    fake_prob = out.get("fake_prob") if isinstance(out, dict) else None
    real_prob = out.get("real_prob") if isinstance(out, dict) else None
    # fallback if your predict_image returns different structure
    if fake_prob is None and real_prob is None:
        # try if it returns {'is_fake': bool, 'confidence': float}
        if isinstance(out, dict) and "is_fake" in out and "confidence" in out:
            is_fake = out["is_fake"]
            confidence = out["confidence"]
            fake_prob = confidence if is_fake else 1.0 - confidence
            real_prob = 1.0 - fake_prob
        else:
            raise ValueError(f"Unknown predict_image output: {out}")
    return {"fake_prob": float(fake_prob), "real_prob": float(real_prob)}

# Gather image files
fake_files = sorted([p for p in FAKE_DIR.glob("**/*") if p.suffix.lower() in (".jpg",".jpeg",".png")])
real_files = sorted([p for p in REAL_DIR.glob("**/*") if p.suffix.lower() in (".jpg",".jpeg",".png")])

print(f"Found {len(fake_files)} fake images and {len(real_files)} real images.")

# Threshold to decide predicted label from fake_prob
THRESHOLD = 0.5

# metrics counters
tp = fp = tn = fn = 0
rows = []

# Process fake images (true label = 'fake')
for p in fake_files:
    res = run_predict(p)
    pred_label = "fake" if res["fake_prob"] >= THRESHOLD else "real"
    true_label = "fake"
    if pred_label == "fake" and true_label == "fake":
        tp += 1
    elif pred_label == "real" and true_label == "fake":
        fn += 1
    elif pred_label == "fake" and true_label == "real":
        fp += 1
    else:
        tn += 1
    rows.append([str(p), true_label, pred_label, res["fake_prob"], res["real_prob"]])

# Process real images (true label = 'real')
for p in real_files:
    res = run_predict(p)
    pred_label = "fake" if res["fake_prob"] >= THRESHOLD else "real"
    true_label = "real"
    if pred_label == "fake" and true_label == "fake":
        tp += 1
    elif pred_label == "real" and true_label == "fake":
        fn += 1
    elif pred_label == "fake" and true_label == "real":
        fp += 1
    else:
        tn += 1
    rows.append([str(p), true_label, pred_label, res["fake_prob"], res["real_prob"]])

# Save CSV
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "true_label", "predicted_label", "fake_prob", "real_prob"])
    writer.writerows(rows)

# Compute metrics
total = tp + tn + fp + fn
accuracy = (tp + tn) / total if total else 0
precision_fake = tp / (tp + fp) if (tp + fp) else 0
recall_fake = tp / (tp + fn) if (tp + fn) else 0
precision_real = tn / (tn + fn) if (tn + fn) else 0
recall_real = tn / (tn + fp) if (tn + fp) else 0

print("=== Summary ===")
print(f"Total images: {total}")
print(f"TP (fake correctly): {tp}")
print(f"FN (fake missed): {fn}")
print(f"FP (real mislabelled as fake): {fp}")
print(f"TN (real correctly): {tn}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (fake): {precision_fake:.4f}, Recall (fake): {recall_fake:.4f}")
print(f"Precision (real): {precision_real:.4f}, Recall (real): {recall_real:.4f}")
print(f"Per-image results saved to: {OUT_CSV}")
