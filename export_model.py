"""Train the Breast Cancer Logistic Regression model and export it to ONNX."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
ONNX_PATH = MODEL_DIR / "breast_cancer_model.onnx"
META_PATH = MODEL_DIR / "feature_metadata.json"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer()
    X = dataset.data.astype(np.float32)
    y = dataset.target
    feature_names = list(dataset.feature_names)

    # Match Week8_Classification.ipynb split and model configuration
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=5000)
    model.fit(X_train, y_train)

    sk_preds = model.predict(X_test)
    sk_probs = model.predict_proba(X_test)
    test_acc = accuracy_score(y_test, sk_preds)
    print(f"Scikit-Learn Test Accuracy: {test_acc:.4f}")

    # Export to ONNX with zipmap=False so probabilities return as a NumPy float array
    onx = to_onnx(
        model,
        X_train[:1],
        options={id(model): {"zipmap": False}},
    )
    ONNX_PATH.write_bytes(onx.SerializeToString())
    print(f"Saved ONNX model to: {ONNX_PATH} ({ONNX_PATH.stat().st_size} bytes)")

    # Verify ONNX Runtime inference matches Scikit-Learn
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_labels, ort_probs = session.run(None, {input_name: X_test})

    assert np.array_equal(sk_preds, ort_labels), "Label mismatch between sklearn and ONNX!"
    max_prob_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    print(f"Max probability difference (sklearn vs ONNX): {max_prob_diff:.2e}")
    assert max_prob_diff < 1e-4, f"Probability mismatch too large: {max_prob_diff}"

    # Export feature bounds, defaults, and sample records for the Streamlit GUI
    malignant_idx = int(np.where(y_test == 0)[0][0])
    benign_idx = int(np.where(y_test == 1)[0][0])

    features = []
    for idx, name in enumerate(feature_names):
        col = dataset.data[:, idx]
        features.append(
            {
                "name": name,
                "min": round(float(np.min(col)), 6),
                "max": round(float(np.max(col)), 6),
                "median": round(float(np.median(col)), 6),
                "step": round(float((np.max(col) - np.min(col)) / 100.0), 6),
            }
        )

    metadata = {
        "model_type": "LogisticRegression (ONNX)",
        "test_accuracy": round(float(test_acc), 4),
        "target_names": {"0": "Malignant", "1": "Benign"},
        "features": features,
        "samples": {
            "malignant": [round(float(v), 6) for v in X_test[malignant_idx]],
            "benign": [round(float(v), 6) for v in X_test[benign_idx]],
        },
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved feature metadata to: {META_PATH}")


if __name__ == "__main__":
    main()
