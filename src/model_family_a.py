"""Baseline classification models for the HIV activity prediction task."""
from __future__ import annotations

import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.config import SMILES_COL, TARGET_COL, LEAKAGE_COLS, RANDOM_STATE
except ImportError:
    SMILES_COL = "smiles"
    TARGET_COL = "HIV_active"
    LEAKAGE_COLS = ["activity"]
    RANDOM_STATE = 42


class SmilesFeaturizer(BaseEstimator, TransformerMixin):
    """Convert SMILES to Morgan fingerprints plus molecular descriptors."""

    def __init__(self, radius=2, n_bits=2048):
        self.radius = radius
        self.n_bits = n_bits
        self.generator = None
        self.scaler = None

    def _raw_features(self, X):
        smiles = X[SMILES_COL] if isinstance(X, pd.DataFrame) else pd.Series(X)
        fps = np.zeros((len(smiles), self.n_bits), dtype=np.float32)
        desc = np.zeros((len(smiles), 7), dtype=np.float64)

        for i, value in enumerate(smiles.fillna("").astype(str)):
            mol = Chem.MolFromSmiles(value) if value else None
            if mol is None:
                continue
            fp = self.generator.GetFingerprint(mol)
            DataStructs.ConvertToNumpyArray(fp, fps[i])
            desc[i] = [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.RingCount(mol),
            ]
        return fps, desc

    def __getstate__(self):
        state = self.__dict__.copy()
        state["generator"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits
        )

    def fit(self, X, y=None):
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits
        )
        _, desc = self._raw_features(X)
        self.scaler = StandardScaler().fit(desc)
        return self

    def transform(self, X):
        fps, desc = self._raw_features(X)
        desc = self.scaler.transform(desc)
        return np.nan_to_num(
            np.hstack([fps, desc]).astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0
        )


def build_models(scale_pos_weight):
    """Return exactly three classifiers; use the best available booster."""
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            penalty="l2",
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        print("Gradient boosting selected: XGBoost")
    except ImportError:
        try:
            from lightgbm import LGBMClassifier
            models["LightGBM"] = LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                class_weight=None,
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=-1,
            )
            print("Gradient boosting selected: LightGBM")
        except ImportError:
            models["HistGradientBoosting"] = HistGradientBoostingClassifier(
                class_weight="balanced",
                learning_rate=0.05,
                max_iter=250,
                random_state=RANDOM_STATE,
            )
            print("Gradient boosting selected: sklearn HistGradientBoostingClassifier")

    return models


def _prepare_training_data(train):
    """Separate target and explicitly remove leakage columns before features."""
    if TARGET_COL not in train.columns or SMILES_COL not in train.columns:
        raise ValueError(
            f"Training CSV must contain {SMILES_COL!r} and {TARGET_COL!r}."
        )

    drop_cols = [TARGET_COL] + [
        col for col in LEAKAGE_COLS if col in train.columns
    ]
    feature_frame = train.drop(columns=drop_cols)
    X = feature_frame[[SMILES_COL]].copy()
    y = train[TARGET_COL].astype(int)
    return X, y


def run_cross_validation(train_csv="train_raw.csv", output_dir="artifacts"):
    os.makedirs(output_dir, exist_ok=True)

    # Only the user-supplied training CSV is read. test_raw.csv is never opened.
    train = pd.read_csv(train_csv)
    X, y = _prepare_training_data(train)

    counts = y.value_counts()
    if len(counts) != 2 or counts.min() < 5:
        raise ValueError(
            "5-fold stratified CV requires at least 5 examples per class."
        )

    n_negative = int(counts.get(0, 0))
    n_positive = int(counts.get(1, 0))
    scale_pos_weight = n_negative / max(n_positive, 1)

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
    }

    rows = []
    fold_rows = []
    models = build_models(scale_pos_weight)

    for name, classifier in models.items():
        pipeline = Pipeline([
            ("featurizer", SmilesFeaturizer()),
            ("classifier", classifier),
        ])
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )

        row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
            for fold_number, value in enumerate(values, start=1):
                fold_rows.append({
                    "model": name,
                    "fold": fold_number,
                    "metric": metric,
                    "score": float(value),
                })
        rows.append(row)

    results = pd.DataFrame(rows).sort_values(
        "pr_auc_mean", ascending=False
    ).reset_index(drop=True)

    results.to_csv(
        os.path.join(output_dir, "cv_results.csv"), index=False
    )
    pd.DataFrame(fold_rows).to_csv(
        os.path.join(output_dir, "cv_fold_metrics.csv"), index=False
    )

    best_name = str(results.iloc[0]["model"])
    best_model = Pipeline([
        ("featurizer", SmilesFeaturizer()),
        ("classifier", models[best_name]),
    ])
    best_model.fit(X, y)
    joblib.dump(best_model, os.path.join(output_dir, "best_model.joblib"))

    with open(os.path.join(output_dir, "best_model.txt"), "w", encoding="utf-8") as f:
        f.write(f"Best model by mean PR-AUC: {best_name}\n")

    ratio = n_negative / max(n_positive, 1)
    best_row = results.iloc[0]
    metric_lines = [
        f"- {metric}: {best_row[f'{metric}_mean']:.6f} "
        f"(std: {best_row[f'{metric}_std']:.6f})"
        for metric in ("pr_auc", "roc_auc", "f1", "precision", "recall")
    ]
    report = "\n".join([
        "# Model Family A - Results",
        "",
        f"- Training rows: {len(train)}",
        f"- Negative class (0): {n_negative}",
        f"- Positive class (1): {n_positive}",
        f"- Negative/positive class ratio: {ratio:.4f}:1",
        "- `test_raw.csv` was never used.",
        "",
        f"## Best model: {best_name}",
        "",
        *metric_lines,
        "",
        "## Cross-validation comparison",
        "",
        results.to_markdown(index=False),
        "",
    ])
    with open(os.path.join(output_dir, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(report)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train_raw.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    print(run_cross_validation(args.train, args.output).to_string(index=False))
