"""Streamlit screening demo: paste SMILES or upload a CSV, rank candidates by P(HIV_active).

Run:  streamlit run app.py
Expects (produced by the team's training step, saved with joblib):
    models/champion_model.joblib      fitted classifier with predict_proba
    models/featurizer_bundle.joblib   bundle returned by featurize_and_scale
    models/threshold.txt              (optional) tuned decision threshold
"""
from __future__ import annotations

import io
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    from src.config import SMILES_COL, TARGET_COL
except ImportError:
    SMILES_COL, TARGET_COL = "smiles", "HIV_active"

MODEL_PATH = os.environ.get("MODEL_PATH", "models/champion_model.joblib")
BUNDLE_PATH = os.environ.get("BUNDLE_PATH", "models/featurizer_bundle.joblib")
THRESHOLD_PATH = os.environ.get("THRESHOLD_PATH", "models/threshold.txt")

st.set_page_config(page_title="HIV Candidate Screening", page_icon="🧪", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    bundle = joblib.load(BUNDLE_PATH)
    threshold = 0.5
    if os.path.exists(THRESHOLD_PATH):
        threshold = float(open(THRESHOLD_PATH).read().strip())
    return model, bundle, threshold


def run_predictions(model, bundle, df: pd.DataFrame) -> pd.DataFrame:
    """Rank every row via the shared predict_candidates interface (top_n = all rows).

    Falls back to a local implementation if the team's version is still a stub.
    """
    try:
        from src.pipeline_stubs import predict_candidates

        return predict_candidates(model, df, top_n=len(df), bundle=bundle)
    except (NotImplementedError, TypeError, ImportError):
        return _fallback_predict(model, bundle, df)


def _fallback_predict(model, bundle, df: pd.DataFrame) -> pd.DataFrame:
    from src.featurization import (DESCRIPTOR_COLS, RDKIT_AVAILABLE,  # noqa: F401
                                   _extract_fallback_structural_counts, _extract_rdkit_features)
    from rdkit import Chem

    smiles = df[SMILES_COL].astype(str).str.strip().drop_duplicates()
    smiles = smiles[smiles.apply(lambda s: bool(s) and Chem.MolFromSmiles(s) is not None)]
    if bundle["backend"] == "rdkit_morgan_descriptors":
        fps, descs, _ = _extract_rdkit_features(smiles, radius=bundle["radius"], n_bits=bundle["n_bits"])
        X = np.hstack([fps, bundle["scaler"].transform(descs)])
    else:
        tfidf = bundle["vectorizer"].transform(smiles).toarray()
        X = np.hstack([tfidf, bundle["scaler"].transform(_extract_fallback_structural_counts(smiles))])
    X = np.nan_to_num(X.astype(np.float32))
    proba = model.predict_proba(X)[:, list(model.classes_).index(1)]
    out = (pd.DataFrame({SMILES_COL: smiles.to_numpy(), "predicted_probability": proba})
           .sort_values("predicted_probability", ascending=False, kind="mergesort").reset_index(drop=True))
    out.insert(0, "rank", out.index + 1)
    return out


def main():
    st.title("🧪 HIV Candidate Screening")
    st.caption("Predicts `HIV_active` probability from SMILES using the saved featurizer and champion model.")

    try:
        model, bundle, default_thr = load_artifacts()
    except FileNotFoundError as e:
        st.error(f"Model artifacts not found ({e.filename}). Place the saved model and featurizer bundle in `models/` "
                 "(see README) or set MODEL_PATH / BUNDLE_PATH.")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Decision threshold", 0.01, 0.99, float(np.clip(default_thr, 0.01, 0.99)), 0.01,
                              help="Probability at or above this is classified Active.")
        top_n = st.number_input("Top-N candidates", 1, 1000, 10)

    tab_paste, tab_csv = st.tabs(["Paste SMILES", "Upload CSV"])
    df = None
    with tab_paste:
        text = st.text_area("One SMILES per line", height=160, placeholder="CCO\nc1ccccc1\nCC(=O)Nc1ccc(O)cc1")
        if text.strip():
            df = pd.DataFrame({SMILES_COL: [s.strip() for s in text.splitlines() if s.strip()]})
    with tab_csv:
        up = st.file_uploader(f"CSV with a `{SMILES_COL}` column", type="csv")
        if up is not None:
            df = pd.read_csv(up)
            if SMILES_COL not in df.columns:
                st.error(f"Column `{SMILES_COL}` not found. Columns: {list(df.columns)}")
                df = None

    if df is None or df.empty:
        st.info("Enter SMILES or upload a CSV to begin.")
        return

    if st.button("Run screening", type="primary"):
        n_in = df[SMILES_COL].nunique()
        with st.spinner("Featurizing and scoring..."):
            ranked = run_predictions(model, bundle, df)
        n_skipped = n_in - len(ranked)
        ranked["predicted_class"] = np.where(ranked["predicted_probability"] >= threshold, "Active", "Inactive")
        ranked["HIV_active_pred"] = (ranked["predicted_probability"] >= threshold).astype(int)

        c1, c2, c3 = st.columns(3)
        c1.metric("Compounds scored", f"{len(ranked):,}")
        c2.metric("Predicted active", f"{int(ranked['HIV_active_pred'].sum()):,}")
        c3.metric("Skipped (invalid SMILES)", f"{max(n_skipped, 0):,}")

        st.subheader(f"Top {int(top_n)} candidates")
        top = ranked.head(int(top_n))
        st.dataframe(top, width="stretch", hide_index=True,
                     column_config={"predicted_probability": st.column_config.ProgressColumn(
                         "predicted_probability", min_value=0.0, max_value=1.0, format="%.3f")})
        st.download_button("⬇️ Download Top-N (CSV)", top.to_csv(index=False).encode(), "top_candidates.csv", "text/csv")
        st.download_button("⬇️ Download all predictions (CSV)", ranked.to_csv(index=False).encode(),
                           "all_predictions.csv", "text/csv")


main()
