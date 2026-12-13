import builtins

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src import model_family_a as mfa


def _tiny_dataframe():
    smiles = [
        "CCO", "CCN", "CCC", "CCCl", "CCBr",
        "c1ccccc1", "CC(=O)O", "CCOC", "CCS", "CNC",
        "CO", "CCF", "C1CCCCC1", "CC=O", "CC#N",
        "O=C=O", "CCCO", "CC(C)O", "NCCO", "CC(=O)N",
    ]
    labels = [0] * 10 + [1] * 10
    return pd.DataFrame({
        "smiles": smiles,
        "HIV_active": labels,
        "activity": np.arange(20),  # leakage column must be excluded
    })


def test_build_models_returns_exactly_three():
    models = mfa.build_models(scale_pos_weight=1.0)
    assert len(models) == 3
    assert "Logistic Regression" in models
    assert "Random Forest" in models
    assert any(name in models for name in (
        "XGBoost", "LightGBM", "HistGradientBoosting"
    ))


def test_leakage_column_is_not_a_feature():
    X, y = mfa._prepare_training_data(_tiny_dataframe())
    assert list(X.columns) == ["smiles"]
    assert "activity" not in X.columns
    assert "HIV_active" not in X.columns
    assert len(y) == 20


def test_cross_validation_runs_and_returns_five_metrics(tmp_path, monkeypatch):
    # Lightweight classifiers keep this unit test quick and deterministic.
    def small_models(scale_pos_weight):
        return {
            "Logistic Regression": LogisticRegression(max_iter=200),
            "Random Forest": RandomForestClassifier(
                n_estimators=5, random_state=42
            ),
            "Test Booster": RandomForestClassifier(
                n_estimators=5, random_state=43
            ),
        }

    monkeypatch.setattr(mfa, "build_models", small_models)
    train_path = tmp_path / "train_raw.csv"
    _tiny_dataframe().to_csv(train_path, index=False)

    result = mfa.run_cross_validation(
        train_csv=str(train_path),
        output_dir=str(tmp_path / "artifacts"),
    )

    expected = {"pr_auc", "roc_auc", "f1", "precision", "recall"}
    assert expected.issubset({
        column.removesuffix("_mean")
        for column in result.columns
        if column.endswith("_mean")
    })
    assert len(result) == 3


def test_never_opens_test_raw_csv(tmp_path, monkeypatch):
    train_path = tmp_path / "train_raw.csv"
    _tiny_dataframe().to_csv(train_path, index=False)

    original_read_csv = pd.read_csv
    opened = []

    def guarded_read_csv(path, *args, **kwargs):
        opened.append(str(path))
        assert "test_raw.csv" not in str(path).lower()
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(mfa.pd, "read_csv", guarded_read_csv)

    # Patch model creation to avoid optional booster dependencies in this test.
    monkeypatch.setattr(mfa, "build_models", lambda scale_pos_weight: {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Random Forest": RandomForestClassifier(n_estimators=5, random_state=42),
        "Test Booster": RandomForestClassifier(n_estimators=5, random_state=43),
    })

    mfa.run_cross_validation(
        train_csv=str(train_path),
        output_dir=str(tmp_path / "artifacts"),
    )
    assert opened
    assert all("test_raw.csv" not in item.lower() for item in opened)
