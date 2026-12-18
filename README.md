# Breast Cancer Detection — ONNX + Streamlit

A deployment-ready Streamlit web application for classifying breast tumor measurements (**Malignant** vs. **Benign**) using a `LogisticRegression` model exported to **ONNX** (`onnxruntime`).

## Project Structure

```text
.
├── app.py                          # Main Streamlit application (deployment entry point)
├── export_model.py                 # Trains sklearn LogisticRegression and exports ONNX + metadata
├── model/
│   ├── breast_cancer_model.onnx    # Exported ONNX classification model
│   └── feature_metadata.json       # Feature names, bounds, defaults, and test presets
├── .streamlit/
│   └── config.toml                 # Streamlit headless & theme configuration
├── requirements.txt                # Minimal production runtime dependencies
├── requirements-dev.txt            # Optional dependencies to re-export the ONNX model
└── .gitignore
```

## Tech Stack

- **UI & Deployment:** Streamlit
- **Model Inference:** ONNX Runtime (`onnxruntime`), NumPy
- **Model Training & Export:** Scikit-Learn (`LogisticRegression`), `skl2onnx`

## Run Locally

1. Install production dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

*(Optional)* To re-train and re-export the `.onnx` model:
```bash
pip install -r requirements-dev.txt
python export_model.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (must be **public** on the free tier of Streamlit Community Cloud).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select this repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud will automatically install `requirements.txt` and launch `app.py`.
