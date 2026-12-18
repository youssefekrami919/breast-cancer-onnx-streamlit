"""Deployment-ready Streamlit GUI for Breast Cancer Classification via ONNX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "breast_cancer_model.onnx"
META_PATH = BASE_DIR / "model" / "feature_metadata.json"

st.set_page_config(
    page_title="Breast Cancer Classifier (ONNX)",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource
def load_onnx_session(model_path: Path) -> tuple[ort.InferenceSession, str]:
    """Load and cache the ONNX Runtime inference session."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {model_path}. Run `python export_model.py` first."
        )
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return session, input_name


@st.cache_data
def load_metadata(meta_path: Path) -> dict[str, Any]:
    """Load and cache feature metadata and sample presets."""
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {meta_path}. Run `python export_model.py` first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def apply_preset(values: list[float]) -> None:
    """Populate session state inputs with a preset feature vector."""
    for idx, val in enumerate(values):
        st.session_state[f"feat_{idx}"] = float(val)


def init_session_state(features: list[dict[str, Any]]) -> None:
    """Ensure all 30 feature inputs have initial values in session state."""
    for idx, feat in enumerate(features):
        key = f"feat_{idx}"
        if key not in st.session_state:
            st.session_state[key] = float(feat["median"])


def predict_onnx(
    session: ort.InferenceSession,
    input_name: str,
    feature_values: list[float],
) -> tuple[float, float]:
    """Run ONNX inference and return (prob_malignant, prob_benign)."""
    input_array = np.array([feature_values], dtype=np.float32)
    _, probabilities = session.run(None, {input_name: input_array})
    prob_malignant = float(probabilities[0][0])
    prob_benign = float(probabilities[0][1])
    return prob_malignant, prob_benign


def main() -> None:
    session, input_name = load_onnx_session(MODEL_PATH)
    metadata = load_metadata(META_PATH)
    features: list[dict[str, Any]] = metadata["features"]
    samples: dict[str, list[float]] = metadata["samples"]

    init_session_state(features)

    st.title("🩺 Breast Cancer Diagnosis Classifier")
    st.caption(
        "Powered by a Scikit-Learn Logistic Regression model exported to **ONNX** "
        "(`onnxruntime`) for lightweight, portable deployment."
    )

    with st.sidebar:
        st.header("Model Info & Presets")
        st.markdown(
            f"- **Model:** `{metadata['model_type']}`\n"
            f"- **Test Accuracy:** `{metadata['test_accuracy']:.2%}`\n"
            f"- **Features:** `{len(features)} numeric inputs`"
        )

        st.divider()
        st.subheader("Quick Test Samples")
        if st.button("Load Malignant Sample (0)", use_container_width=True):
            apply_preset(samples["malignant"])
        if st.button("Load Benign Sample (1)", use_container_width=True):
            apply_preset(samples["benign"])
        if st.button("Reset to Median", use_container_width=True):
            apply_preset([f["median"] for f in features])

        st.divider()
        threshold = st.slider(
            "Benign Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Predict Benign (1) if P(Benign) >= threshold; otherwise Malignant (0).",
        )

    st.subheader("Tumor Cell Nuclei Measurements")
    st.write(
        "Enter the 30 diagnostic measurements below (or load a preset from the sidebar), "
        "then click **Predict Diagnosis**."
    )

    tab_groups = [
        ("Mean Features (1–10)", 0, 10),
        ("Standard Error Features (11–20)", 10, 20),
        ("Worst Features (21–30)", 20, 30),
    ]

    tabs = st.tabs([title for title, _, _ in tab_groups])
    for tab, (_, start_idx, end_idx) in zip(tabs, tab_groups):
        with tab:
            col1, col2 = st.columns(2)
            for offset, idx in enumerate(range(start_idx, end_idx)):
                feat = features[idx]
                target_col = col1 if offset % 2 == 0 else col2
                with target_col:
                    st.number_input(
                        label=feat["name"].title(),
                        min_value=0.0,
                        max_value=float(feat["max"]) * 5.0,
                        step=max(float(feat["step"]), 1e-6),
                        format="%.6f",
                        key=f"feat_{idx}",
                    )

    st.divider()
    if st.button("Predict Diagnosis", type="primary", use_container_width=True):
        input_vector = [float(st.session_state[f"feat_{i}"]) for i in range(len(features))]
        prob_malignant, prob_benign = predict_onnx(session, input_name, input_vector)

        predicted_class = 1 if prob_benign >= threshold else 0

        res_col1, res_col2, res_col3 = st.columns([2, 1, 1])
        with res_col1:
            if predicted_class == 0:
                st.error(
                    "### Prediction: Malignant (Class 0)\n"
                    "The tumor measurements indicate a high risk of malignancy."
                )
            else:
                st.success(
                    "### Prediction: Benign (Class 1)\n"
                    "The tumor measurements indicate a benign classification."
                )

        with res_col2:
            st.metric("Malignant (0)", f"{prob_malignant:.2%}")
            st.progress(min(max(prob_malignant, 0.0), 1.0))

        with res_col3:
            st.metric("Benign (1)", f"{prob_benign:.2%}")
            st.progress(min(max(prob_benign, 0.0), 1.0))

        st.info(
            "Disclaimer: This application is for educational machine learning demonstration "
            "only and should not be used for real clinical diagnosis."
        )


if __name__ == "__main__":
    main()
