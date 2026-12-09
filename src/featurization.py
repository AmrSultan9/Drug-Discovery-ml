from __future__ import annotations

import os
import re
from typing import Any, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

try:
    from src.config import LEAKAGE_COLS, RANDOM_STATE, SMILES_COL, TARGET_COL
except ImportError:
    SMILES_COL = "smiles"
    TARGET_COL = "HIV_active"
    LEAKAGE_COLS = ["activity"]
    RANDOM_STATE = 42

DESCRIPTOR_COLS = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
]

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    RDKIT_AVAILABLE = True
except ImportError:
    Chem = None
    Descriptors = None
    rdFingerprintGenerator = None
    RDKIT_AVAILABLE = False


def _sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Drop known leakage columns before featurization."""
    cols_to_drop = [c for c in LEAKAGE_COLS if c in df.columns]
    return df.drop(columns=cols_to_drop, errors="ignore").copy()


def _extract_rdkit_features(
    smiles_series: pd.Series,
    radius: int = 2,
    n_bits: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute Morgan fingerprints and raw continuous physicochemical descriptors."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    n_samples = len(smiles_series)
    fps = np.zeros((n_samples, n_bits), dtype=np.float32)
    descs = np.zeros((n_samples, len(DESCRIPTOR_COLS)), dtype=np.float64)

    for idx, smi in enumerate(smiles_series.fillna("").astype(str)):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue

        fps[idx] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        raw_vals = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
        ]
        descs[idx] = np.nan_to_num(
            np.asarray(raw_vals, dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    fp_names = [f"morgan_r{radius}_{i}" for i in range(n_bits)]
    return fps, descs, fp_names


def _extract_fallback_structural_counts(smiles_series: pd.Series) -> np.ndarray:
    """Extract lightweight structural/character counts when RDKit is unavailable."""
    rows = []
    for smi in smiles_series.fillna("").astype(str):
        length = float(len(smi))
        c_count = float(len(re.findall(r"C(?![a-z])", smi)))
        n_count = float(len(re.findall(r"N(?![a-z])", smi)))
        o_count = float(len(re.findall(r"O(?![a-z])", smi)))
        s_count = float(len(re.findall(r"S(?![a-z])", smi)))
        halogen_count = float(len(re.findall(r"(Cl|Br|F|I)", smi)))
        ring_digits = float(len(re.findall(r"[0-9]", smi)))
        branches = float(smi.count("("))
        rows.append(
            [
                length,
                c_count,
                n_count,
                o_count,
                s_count,
                halogen_count,
                ring_digits,
                branches,
            ]
        )
    return np.nan_to_num(
        np.asarray(rows, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def featurize_and_scale(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    radius: int = 2,
    n_bits: int = 2048,
    return_dataframe: bool = False,
) -> Tuple[Any, np.ndarray, Any, np.ndarray, dict[str, Any]]:
    """
    Featurize SMILES strings and scale continuous descriptors using train_df only.

    Returns
    -------
    X_train, y_train, X_test, y_test, fitted_featurizer_bundle
    """
    train_clean = _sanitize_df(train_df)
    test_clean = _sanitize_df(test_df)

    if SMILES_COL not in train_clean.columns or SMILES_COL not in test_clean.columns:
        raise KeyError(f"Expected SMILES column '{SMILES_COL}' in train_df and test_df.")
    if TARGET_COL not in train_clean.columns or TARGET_COL not in test_clean.columns:
        raise KeyError(f"Expected target column '{TARGET_COL}' in train_df and test_df.")

    y_train = train_clean[TARGET_COL].to_numpy()
    y_test = test_clean[TARGET_COL].to_numpy()

    scaler = StandardScaler()

    if RDKIT_AVAILABLE:
        train_fps, train_descs_raw, fp_names = _extract_rdkit_features(
            train_clean[SMILES_COL], radius=radius, n_bits=n_bits
        )
        test_fps, test_descs_raw, _ = _extract_rdkit_features(
            test_clean[SMILES_COL], radius=radius, n_bits=n_bits
        )

        # Fit scaler strictly on train continuous descriptors, then transform test
        train_descs_scaled = scaler.fit_transform(train_descs_raw)
        test_descs_scaled = scaler.transform(test_descs_raw)

        X_train_arr = np.hstack([train_fps, train_descs_scaled]).astype(np.float32)
        X_test_arr = np.hstack([test_fps, test_descs_scaled]).astype(np.float32)
        feature_names = fp_names + [f"scaled_{col}" for col in DESCRIPTOR_COLS]
        backend = "rdkit_morgan_descriptors"
        vectorizer = None
    else:
        train_smiles = train_clean[SMILES_COL].fillna("").astype(str)
        test_smiles = test_clean[SMILES_COL].fillna("").astype(str)

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=n_bits,
            sublinear_tf=True,
        )
        train_tfidf = vectorizer.fit_transform(train_smiles).toarray().astype(np.float32)
        test_tfidf = vectorizer.transform(test_smiles).toarray().astype(np.float32)

        train_struct_raw = _extract_fallback_structural_counts(train_smiles)
        test_struct_raw = _extract_fallback_structural_counts(test_smiles)

        train_struct_scaled = scaler.fit_transform(train_struct_raw)
        test_struct_scaled = scaler.transform(test_struct_raw)

        X_train_arr = np.hstack([train_tfidf, train_struct_scaled]).astype(np.float32)
        X_test_arr = np.hstack([test_tfidf, test_struct_scaled]).astype(np.float32)

        struct_names = [
            "scaled_smiles_len",
            "scaled_count_C",
            "scaled_count_N",
            "scaled_count_O",
            "scaled_count_S",
            "scaled_count_halogen",
            "scaled_count_ring_digits",
            "scaled_count_branches",
        ]
        tfidf_names = [f"tfidf_{name}" for name in vectorizer.get_feature_names_out()]
        feature_names = tfidf_names + struct_names
        backend = "fallback_char_tfidf_structural"

    X_train_arr = np.nan_to_num(
        X_train_arr, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    X_test_arr = np.nan_to_num(
        X_test_arr, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    assert np.isfinite(X_train_arr).all(), "Non-finite values found in X_train"
    assert np.isfinite(X_test_arr).all(), "Non-finite values found in X_test"

    fitted_featurizer_bundle: dict[str, Any] = {
        "backend": backend,
        "radius": radius,
        "n_bits": n_bits,
        "descriptor_cols": DESCRIPTOR_COLS,
        "scaler": scaler,
        "vectorizer": vectorizer,
        "feature_names": feature_names,
        "random_state": RANDOM_STATE,
    }

    if return_dataframe:
        X_train: Any = pd.DataFrame(
            X_train_arr, columns=feature_names, index=train_df.index
        )
        X_test: Any = pd.DataFrame(
            X_test_arr, columns=feature_names, index=test_df.index
        )
    else:
        X_train = X_train_arr
        X_test = X_test_arr

    return X_train, y_train, X_test, y_test, fitted_featurizer_bundle


def save_features_for_modeling(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray,
    X_test: np.ndarray | pd.DataFrame,
    y_test: np.ndarray,
    bundle: dict[str, Any],
    output_dir: str = "data/processed/features",
) -> None:
    """Save compact float32 arrays and feature names for fast modeling loads."""
    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(output_dir, "hiv_featurized.npz"),
        X_train=np.asarray(X_train, dtype=np.float32),
        y_train=np.asarray(y_train),
        X_test=np.asarray(X_test, dtype=np.float32),
        y_test=np.asarray(y_test),
        feature_names=np.asarray(bundle["feature_names"], dtype=str),
    )
