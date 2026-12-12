"""Train a quick baseline on train_raw.csv and save artifacts + evaluation plots.

Only a stand-in so the app/evaluation can be demoed before the team's champion model is saved.
Replace models/champion_model.joblib with the real champion (same bundle + joblib format).
"""
import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TARGET_COL
from src.evaluation import evaluate_model, tune_threshold
from src.featurization import featurize_and_scale

train = pd.read_csv("train_raw.csv")
test = pd.read_csv("test_raw.csv")
fit_df, val_df = train_test_split(train, test_size=0.2, stratify=train[TARGET_COL], random_state=RANDOM_STATE)
X_tr, y_tr, X_val, y_val, bundle = featurize_and_scale(fit_df, val_df)
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE).fit(X_tr, y_tr)
thr = tune_threshold(y_val, model.predict_proba(X_val)[:, 1])  # tuned on validation, not test

_, _, X_te, y_te, _ = featurize_and_scale(fit_df, test)
print(evaluate_model(y_te, model.predict_proba(X_te)[:, 1], thr, "reports", "baseline").to_string(index=False))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/champion_model.joblib")
joblib.dump(bundle, "models/featurizer_bundle.joblib")
open("models/threshold.txt", "w").write(f"{thr:.4f}")
print("saved artifacts, threshold =", round(thr, 4))
