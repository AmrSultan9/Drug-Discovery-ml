
import argparse
import inspect
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------
# Project paths and shared configuration
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.config import (
        SMILES_COL,
        TARGET_COL,
        LEAKAGE_COLS,
        RANDOM_STATE,
        TRAIN_CSV_PATH,
        TEST_CSV_PATH,
    )
except ImportError:
    SMILES_COL = "smiles"
    TARGET_COL = "HIV_active"
    LEAKAGE_COLS = ["activity"]
    RANDOM_STATE = 42
    TRAIN_CSV_PATH = "data/processed/train_raw.csv"
    TEST_CSV_PATH = "data/processed/test_raw.csv"

FP_BITS = 2048
FP_RADIUS = 2
FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_BITS,
)

# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------
def featurize(smiles_list):
    """
    Convert SMILES into Morgan fingerprints + 7 molecular descriptors.

    Returns:
        X: feature matrix containing only valid molecules
        valid_mask: Boolean mask aligned with the original input rows
    """
    rows = []
    valid_mask = []

    for smiles in smiles_list:
        molecule = Chem.MolFromSmiles(str(smiles))

        if molecule is None:
            valid_mask.append(False)
            continue

        fingerprint = FINGERPRINT_GENERATOR.GetFingerprintAsNumPy(
            molecule
        ).astype(np.float32)

        descriptors = np.asarray(
            [
                Descriptors.MolWt(molecule),
                Descriptors.MolLogP(molecule),
                rdMolDescriptors.CalcTPSA(molecule),
                rdMolDescriptors.CalcNumHBD(molecule),
                rdMolDescriptors.CalcNumHBA(molecule),
                rdMolDescriptors.CalcNumRings(molecule),
                rdMolDescriptors.CalcNumRotatableBonds(molecule),
            ],
            dtype=np.float32,
        )

        rows.append(np.concatenate([fingerprint, descriptors]))
        valid_mask.append(True)

    valid_mask = np.asarray(valid_mask, dtype=bool)

    if not rows:
        raise ValueError(
            "No valid SMILES strings were found. Check the input dataset."
        )

    X = np.vstack(rows).astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinite values.")

    return X, valid_mask


def resolve_project_path(path):
    """Resolve relative data paths from the project root."""
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_training_data(path):
    """Load data, remove leakage columns, and discard invalid SMILES."""
    path = resolve_project_path(path)
    df = pd.read_csv(path)

    required = [SMILES_COL, TARGET_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")

    df = df.drop(
        columns=[column for column in LEAKAGE_COLS if column in df.columns]
    )
    df = df.dropna(subset=[SMILES_COL, TARGET_COL]).reset_index(drop=True)

    X, valid_mask = featurize(df[SMILES_COL])
    y = df.loc[valid_mask, TARGET_COL].astype(int).to_numpy()

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{TARGET_COL} must contain only binary labels 0 and 1.")

    if len(np.unique(y)) != 2:
        raise ValueError("Both classes (0 and 1) must be present.")

    print(
        f"[load] {path}: {len(y)} usable rows; "
        f"{int((~valid_mask).sum())} invalid SMILES removed; "
        f"positive rate = {y.mean():.4f}"
    )

    return X, y


# ---------------------------------------------------------------------
# Model search
# ---------------------------------------------------------------------
def build_base_model():
    """Build HGB while remaining compatible with older sklearn versions."""
    parameters = inspect.signature(
        HistGradientBoostingClassifier
    ).parameters

    kwargs = {
        "early_stopping": False,
        "random_state": RANDOM_STATE,
    }

    # class_weight was added to HistGradientBoostingClassifier in newer
    # sklearn versions. Older versions use sample_weight in fit_search().
    if "class_weight" in parameters:
        kwargs["class_weight"] = "balanced"

    return HistGradientBoostingClassifier(**kwargs)


def parameter_space():
    return {
        "learning_rate": loguniform(0.01, 0.3),
        "max_iter": randint(100, 500),
        "max_leaf_nodes": randint(8, 64),
        "max_depth": [None, 4, 6, 8, 10],
        "min_samples_leaf": randint(10, 100),
        "l2_regularization": loguniform(1e-3, 10),
    }


def fit_search(X, y, n_iter, cv_splits, verbose=0):
    """Tune HGB using only the X/y passed to this function."""
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = RandomizedSearchCV(
        estimator=build_base_model(),
        param_distributions=parameter_space(),
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=verbose,
        refit=True,
        return_train_score=False,
    )

    fit_kwargs = {}
    supports_class_weight = (
        "class_weight"
        in inspect.signature(HistGradientBoostingClassifier).parameters
    )

    if not supports_class_weight:
        fit_kwargs["sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y,
        )

    search.fit(X, y, **fit_kwargs)
    return search


# ---------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------
def best_threshold(y_true, probabilities, beta):
    """Choose the threshold maximizing F-beta on training OOF predictions."""
    thresholds = np.linspace(0.01, 0.99, 197)

    scores = [
        fbeta_score(
            y_true,
            probabilities >= threshold,
            beta=beta,
            zero_division=0,
        )
        for threshold in thresholds
    ]

    best_index = int(np.argmax(scores))
    return float(thresholds[best_index]), float(scores[best_index])


def nested_oof_probabilities(X, y, n_iter, outer_splits, inner_splits):
    """
    Produce out-of-fold probabilities.

    For each outer fold, hyperparameters are selected using only that
    outer fold's training portion. The outer validation fold is never
    involved in that fold's hyperparameter search.
    """
    outer_cv = StratifiedKFold(
        n_splits=outer_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = np.zeros(len(y), dtype=np.float64)

    for fold_number, (train_indices, valid_indices) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):
        print(
            f"[threshold CV] outer fold {fold_number}/{outer_splits}: "
            f"tuning on {len(train_indices)} rows"
        )

        X_outer_train = X[train_indices]
        y_outer_train = y[train_indices]
        X_outer_valid = X[valid_indices]

        fold_search = fit_search(
            X_outer_train,
            y_outer_train,
            n_iter=n_iter,
            cv_splits=inner_splits,
            verbose=0,
        )

        oof_probabilities[valid_indices] = (
            fold_search.best_estimator_.predict_proba(X_outer_valid)[:, 1]
        )

        print(
            f"[threshold CV] fold {fold_number} inner best AP = "
            f"{fold_search.best_score_:.4f}"
        )

    return oof_probabilities


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------
def main(args):
    beta = {"f1": 1.0, "f2": 2.0}[args.metric]

    # 1) Load training data only.
    X_train, y_train = load_training_data(args.train)

    # Check that the minority class can support the requested CV splits.
    minority_count = int(np.bincount(y_train).min())
    if minority_count < max(args.outer_splits, args.inner_splits):
        raise ValueError(
            "Not enough samples in the minority class for the selected "
            "cross-validation split counts."
        )

    # 2) Nested OOF predictions for threshold selection.
    oof_probabilities = nested_oof_probabilities(
        X_train,
        y_train,
        n_iter=args.n_iter,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )

    threshold, oof_fbeta = best_threshold(
        y_train,
        oof_probabilities,
        beta=beta,
    )

    oof_ap = average_precision_score(y_train, oof_probabilities)
    oof_roc_auc = roc_auc_score(y_train, oof_probabilities)

    print(
        f"[threshold] selected {args.metric.upper()} threshold = "
        f"{threshold:.3f}; OOF F-beta = {oof_fbeta:.4f}"
    )
    print(
        f"[OOF] Average Precision = {oof_ap:.4f}; "
        f"ROC-AUC = {oof_roc_auc:.4f}"
    )

    # 3) Final hyperparameter search on all training data.
    # The test set is not used in tuning or threshold selection.
    final_search = fit_search(
        X_train,
        y_train,
        n_iter=args.n_iter,
        cv_splits=args.final_cv_splits,
        verbose=2,
    )

    model = final_search.best_estimator_
    print(f"[final search] best CV Average Precision = {final_search.best_score_:.4f}")
    print(f"[final search] best parameters = {final_search.best_params_}")

    # 4) Save model and threshold metadata before final test evaluation.
    output_dir = resolve_project_path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "champion_model.joblib"
    metadata_path = output_dir / "threshold.json"

    joblib.dump(model, model_path)

    metadata = {
        "model": "HistGradientBoostingClassifier",
        "features": (
            f"Morgan fingerprint radius={FP_RADIUS}, bits={FP_BITS}, "
            "plus 7 molecular descriptors"
        ),
        "target": TARGET_COL,
        "leakage_columns_removed": list(LEAKAGE_COLS),
        "random_state": RANDOM_STATE,
        "threshold_method": "nested stratified out-of-fold predictions",
        "outer_cv": f"StratifiedKFold({args.outer_splits})",
        "inner_cv": f"StratifiedKFold({args.inner_splits})",
        "final_search_cv": f"StratifiedKFold({args.final_cv_splits})",
        "search_scoring": "average_precision",
        "n_iter": args.n_iter,
        "best_params": final_search.best_params_,
        "final_best_cv_average_precision": float(final_search.best_score_),
        "threshold_metric": args.metric,
        "threshold": threshold,
        "oof_fbeta": oof_fbeta,
        "oof_average_precision": float(oof_ap),
        "oof_roc_auc": float(oof_roc_auc),
    }

    # 5) Single final test evaluation. Do not use test results to retune.
    X_test, y_test = load_training_data(args.test)
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1],
    ).ravel()

    test_metrics = {
        "average_precision": float(
            average_precision_score(y_test, test_probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, test_predictions, zero_division=0)
        ),
        "f1": float(
            fbeta_score(y_test, test_predictions, beta=1, zero_division=0)
        ),
        "f2": float(
            fbeta_score(y_test, test_predictions, beta=2, zero_division=0)
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    metadata["final_test_metrics"] = test_metrics

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("[test] Final test metrics:")
    print(json.dumps(test_metrics, indent=2))
    print(f"[done] Model saved to: {model_path}")
    print(f"[done] Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tune Family B HistGradientBoosting model."
    )
    parser.add_argument("--train", default=TRAIN_CSV_PATH)
    parser.add_argument("--test", default=TEST_CSV_PATH)
    parser.add_argument("--out_dir", default="models")
    parser.add_argument("--n_iter", type=int, default=25)
    parser.add_argument("--metric", choices=["f1", "f2"], default="f2")
    parser.add_argument("--outer_splits", type=int, default=5)
    parser.add_argument("--inner_splits", type=int, default=4)
    parser.add_argument("--final_cv_splits", type=int, default=5)

    arguments = parser.parse_args()

    if arguments.n_iter < 1:
        parser.error("--n_iter must be at least 1")

    main(arguments)
