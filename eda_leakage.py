"""EDA + leakage verification on train_raw.csv. Run from the repo root: python eda_leakage.py"""
import pandas as pd

import os
from src.config import LEAKAGE_COLS, SMILES_COL, TARGET_COL, TEST_CSV_PATH, TRAIN_CSV_PATH


def _resolve(path):
    """Use the config path if it exists, else fall back to the file name in the repo root."""
    return path if os.path.exists(path) else os.path.basename(path)


train = pd.read_csv(_resolve(TRAIN_CSV_PATH))
test = pd.read_csv(_resolve(TEST_CSV_PATH))

print("== Size ==")
print("train:", train.shape, "| test:", test.shape)

print("\n== Class imbalance (train) ==")
vc = train[TARGET_COL].value_counts()
print(vc)
print(f"inactive:active = {vc[0] / vc[1]:.1f}:1")

print("\n== Missing values ==")
print(train.isna().sum())

print("\n== Duplicate SMILES ==")
print("duplicate rows by SMILES:", train[SMILES_COL].duplicated().sum())
conflict = train.groupby(SMILES_COL)[TARGET_COL].nunique()
print("SMILES with conflicting labels:", int((conflict > 1).sum()))

print("\n== SMILES length ==")
print(train[SMILES_COL].astype(str).str.len().describe())

print("\n== Leakage proof ==")
for col in LEAKAGE_COLS:
    print(pd.crosstab(train[col], train[TARGET_COL]))  # CI -> 0 only, CM/CA -> 1 only

print("\n== Class proportions train vs test ==")
print(pd.DataFrame({
    "train": train[TARGET_COL].value_counts(normalize=True),
    "test": test[TARGET_COL].value_counts(normalize=True),
}))

print("\n== SMILES overlap train/test ==")
print(len(set(train[SMILES_COL]) & set(test[SMILES_COL])))
