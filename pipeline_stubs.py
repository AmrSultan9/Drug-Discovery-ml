import logging
from collections import Counter

import numpy as np
import pandas as pd

try:
    from src.config import LEAKAGE_COLS, RANDOM_STATE, SMILES_COL, TARGET_COL
except ImportError:
    from config import LEAKAGE_COLS, RANDOM_STATE, SMILES_COL, TARGET_COL

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _is_valid_smiles(smiles: str) -> bool:
    """Validate a SMILES string using RDKit if available, else basic syntax checks."""
    if not isinstance(smiles, str):
        return False
    s = smiles.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    if s.count("(") != s.count(")"):
        return False

    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        return Chem.MolFromSmiles(s) is not None
    except ImportError:
        return True


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Ali: drop leakage columns, handle missing/invalid/duplicate SMILES & outliers."""
    cleaned = df.copy()
    initial_rows = len(cleaned)
    logger.info("clean_data: starting with %d rows", initial_rows)

    # 1. Drop leakage columns (e.g., 'activity')
    cols_to_drop = [col for col in LEAKAGE_COLS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)
        logger.info("clean_data: dropped leakage columns %s", cols_to_drop)

    # 2. Remove null/empty SMILES
    cleaned = cleaned.dropna(subset=[SMILES_COL])
    cleaned[SMILES_COL] = cleaned[SMILES_COL].astype(str).str.strip()
    cleaned = cleaned[cleaned[SMILES_COL] != ""]
    after_null_rows = len(cleaned)

    # 3. Validate SMILES syntax
    valid_mask = cleaned[SMILES_COL].apply(_is_valid_smiles)
    cleaned = cleaned[valid_mask]
    after_valid_rows = len(cleaned)

    # 4. Handle duplicate SMILES (drop exact duplicates, resolve conflicting labels)
    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[SMILES_COL, TARGET_COL])
        label_counts = cleaned.groupby(SMILES_COL)[TARGET_COL].nunique()
        conflicting_smiles = label_counts[label_counts > 1].index
        if len(conflicting_smiles) > 0:
            logger.warning(
                "clean_data: dropping %d SMILES with conflicting %s labels",
                len(conflicting_smiles),
                TARGET_COL,
            )
            cleaned = cleaned[~cleaned[SMILES_COL].isin(conflicting_smiles)]
    else:
        cleaned = cleaned.drop_duplicates(subset=[SMILES_COL])

    cleaned = cleaned.reset_index(drop=True)
    final_rows = len(cleaned)
    logger.info(
        "clean_data: %d -> %d rows (removed %d null/empty, %d invalid SMILES, %d duplicates/conflicts)",
        initial_rows,
        final_rows,
        initial_rows - after_null_rows,
        after_null_rows - after_valid_rows,
        after_valid_rows - final_rows,
    )
    return cleaned


def _format_class_dist(y) -> str:
    counts = Counter(y)
    if len(counts) == 2 and 0 in counts and 1 in counts and counts[1] > 0:
        ratio = counts[0] / counts[1]
        return f"{dict(counts)} (ratio {ratio:.2f}:1)"
    return str(dict(counts))


def balance_train_data(X_train, y_train, strategy: str = "smote"):
    """Ali: handle class imbalance on training data only (never call on test/val data)."""
    logger.info("balance_train_data: before balancing -> %s", _format_class_dist(y_train))

    if strategy == "class_weight":
        logger.info("balance_train_data: using class_weight='balanced' (no resampling applied)")
        return X_train, y_train

    if strategy == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(random_state=RANDOM_STATE)
    elif strategy == "random_over":
        from imblearn.over_sampling import RandomOverSampler

        sampler = RandomOverSampler(random_state=RANDOM_STATE)
    elif strategy == "smote_tomek":
        from imblearn.combine import SMOTETomek

        sampler = SMOTETomek(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Unknown balancing strategy: {strategy}")

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    logger.info(
        "balance_train_data (%s): after balancing -> %s",
        strategy,
        _format_class_dist(y_res),
    )
    return X_res, y_res


def featurize_and_scale(train_df, test_df, **kwargs):
    """Amr: generate molecular features (descriptors/fingerprints) and fit/transform scaling."""
    try:
        from src.featurization import featurize_and_scale as _featurize_and_scale
    except ImportError:
        from featurization import featurize_and_scale as _featurize_and_scale

    return _featurize_and_scale(train_df, test_df, **kwargs)


def _featurize_with_bundle(smiles: pd.Series, bundle: dict) -> np.ndarray:
    """Featurize unlabeled SMILES using a bundle fitted on the training set (no refitting)."""
    try:
        from src import featurization as feat
    except ImportError:
        import featurization as feat

    smiles = smiles.fillna("").astype(str)
    if bundle["backend"] == "rdkit_morgan_descriptors":
        fps, descs, _ = feat._extract_rdkit_features(
            smiles, radius=bundle["radius"], n_bits=bundle["n_bits"]
        )
        X = np.hstack([fps, bundle["scaler"].transform(descs)])
    else:
        tfidf = bundle["vectorizer"].transform(smiles).toarray()
        struct = feat._extract_fallback_structural_counts(smiles)
        X = np.hstack([tfidf, bundle["scaler"].transform(struct)])
    return np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def predict_candidates(model, compounds_df, top_n=10, bundle=None, X=None):
    """Abdulrahman: rank compounds by predicted P(HIV_active = 1) and return the top_n.

    Provide either `bundle` (from featurize_and_scale, fitted on train only) or a
    pre-computed feature matrix `X` aligned row-by-row with `compounds_df`.
    Returns a DataFrame: rank, smiles, predicted_probability.
    """
    if SMILES_COL not in compounds_df.columns:
        raise KeyError(f"Expected SMILES column '{SMILES_COL}' in compounds_df.")
    if not hasattr(model, "predict_proba"):
        raise AttributeError("model must implement predict_proba to rank candidates.")

    pool = compounds_df.reset_index(drop=True)
    if X is None:
        if bundle is None:
            raise ValueError("Pass `bundle` (to featurize SMILES) or a pre-computed `X`.")
        X = _featurize_with_bundle(pool[SMILES_COL], bundle)
    else:
        X = np.asarray(X)
        if len(X) != len(pool):
            raise ValueError("X must have the same number of rows as compounds_df.")

    # Invalid SMILES would otherwise get an all-zero feature vector and a meaningless score
    valid = pool[SMILES_COL].apply(_is_valid_smiles).to_numpy()
    if not valid.all():
        logger.warning("predict_candidates: skipping %d invalid SMILES", int((~valid).sum()))

    pos_idx = list(model.classes_).index(1)
    proba = model.predict_proba(X[valid])[:, pos_idx]

    result = pd.DataFrame(
        {
            SMILES_COL: pool.loc[valid, SMILES_COL].astype(str).str.strip().to_numpy(),
            "predicted_probability": proba,
        }
    )
    result = (
        result.drop_duplicates(subset=SMILES_COL)
        .sort_values("predicted_probability", ascending=False, kind="mergesort")
        .head(top_n)
        .reset_index(drop=True)
    )
    result.insert(0, "rank", result.index + 1)
    return result
