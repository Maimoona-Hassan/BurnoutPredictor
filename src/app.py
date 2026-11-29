from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = PROJECT_ROOT / "models" / "burnout_artifact.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"


@st.cache_resource
def load_artifact(artifact_path: Path) -> Dict[str, Any]:
    return joblib.load(artifact_path)


def predict_single(student_data: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])
    pos_label = artifact["pos_label"]
    best_model = artifact["best_model"]

    input_df = pd.DataFrame([student_data])
    prob = float(pipeline.predict_proba(input_df)[:, 1][0])
    is_at_risk = prob >= threshold

    return {
        "model": best_model,
        "positive_label": str(pos_label),
        "probability": round(prob, 4),
        "threshold": round(threshold, 4),
        "prediction": str(pos_label) if is_at_risk else f"Not {pos_label}",
        "is_at_risk": bool(is_at_risk),
    }


st.set_page_config(page_title="BurnoutGuard — Student Burnout Predictor", page_icon="🛡️", layout="centered")

st.title("🛡️ BurnoutGuard")
st.caption("Leak-free machine learning risk screening for student burnout & mental strain.")

if not DEFAULT_ARTIFACT.exists():
    st.error(f"Model artifact not found at `{DEFAULT_ARTIFACT}`. Run `python src/train.py` first.")
    st.stop()

artifact = load_artifact(DEFAULT_ARTIFACT)
pipeline = artifact["pipeline"]
preprocessor = pipeline.named_steps["prep"]

num_cols = []
cat_cols = []
cat_categories = {}

for name, transformer, cols in preprocessor.transformers_:
    if name == "num":
        num_cols = list(cols)
    elif name == "cat":
        cat_cols = list(cols)
        encoder = transformer.named_steps.get("encoder")
        if encoder is not None and hasattr(encoder, "categories_"):
            for col, cats in zip(cat_cols, encoder.categories_):
                cat_categories[col] = [str(c) for c in cats]

st.subheader("Enter Student Profile")

with st.form("burnout_form"):
    user_inputs = {}

    for col in num_cols:
        user_inputs[col] = st.number_input(label=col, value=20.0 if "age" in col.lower() else 0.0, step=1.0)

    for col in cat_cols:
        options = cat_categories.get(col, [])
        if options:
            user_inputs[col] = st.selectbox(label=col, options=options)
        else:
            user_inputs[col] = st.text_input(label=col)

    submitted = st.form_submit_button("Assess Burnout Risk")

if submitted:
    result = predict_single(user_inputs, artifact)
    prob_pct = result["probability"] * 100
    thr_pct = result["threshold"] * 100

    st.divider()
    st.subheader("Assessment Result")

    col1, col2 = st.columns(2)
    col1.metric("Predicted Risk Probability", f"{prob_pct:.1f}%")
    col2.metric("Decision Threshold", f"{thr_pct:.1f}%")

    if result["is_at_risk"]:
        st.warning(
            f"**Elevated Risk Detected ({result['prediction']})** — Probability exceeds the tuned "
            f"recall-oriented threshold ({thr_pct:.1f}%)."
        )
    else:
        st.success(
            f"**Lower Risk ({result['prediction']})** — Probability is below the tuned threshold ({thr_pct:.1f}%)."
        )

    st.caption(f"Model: `{result['model']}` | Educational & portfolio screening tool, not a clinical diagnosis.")

if (REPORT_DIR / "feature_importance.png").exists():
    with st.expander("View Model Diagnostics & Top Drivers"):
        st.image(str(REPORT_DIR / "feature_importance.png"), caption="Top Permutation Feature Importances")
        if (REPORT_DIR / "confusion_matrix_tuned.png").exists():
            st.image(str(REPORT_DIR / "confusion_matrix_tuned.png"), caption="Held-Out Test Confusion Matrix")