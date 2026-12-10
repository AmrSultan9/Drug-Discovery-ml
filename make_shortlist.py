"""Final shortlist. Run from the repo root AFTER the final tuned model is merged.
Adjust MODEL_PATH, and keep featurize_and_scale args identical to the ones used in modeling."""
import joblib
import pandas as pd

import os
from src.config import SMILES_COL, TARGET_COL, TEST_CSV_PATH, TRAIN_CSV_PATH
from src.featurization import featurize_and_scale
from src.pipeline_stubs import predict_candidates

MODEL_PATH = "models/final_model.joblib"   # TODO: real path
TOP_N = 50


def _resolve(path):
    """Use the config path if it exists, else fall back to the file name in the repo root."""
    return path if os.path.exists(path) else os.path.basename(path)


train = pd.read_csv(_resolve(TRAIN_CSV_PATH))
test = pd.read_csv(_resolve(TEST_CSV_PATH))

# Re-fit the featurizer on TRAIN only (deterministic) to get the same bundle the model saw
_, _, _, _, bundle = featurize_and_scale(train, test)
model = joblib.load(MODEL_PATH)

shortlist = predict_candidates(model, test, top_n=TOP_N, bundle=bundle)
shortlist.to_csv("results/top_candidates.csv", index=False)
print(shortlist.head(10))

# Sanity check only (labels are NOT used for ranking)
labels = test.drop_duplicates(SMILES_COL).set_index(SMILES_COL)[TARGET_COL]
print(f"true actives in top {TOP_N}:", int(labels.reindex(shortlist[SMILES_COL]).sum()))
