# Drug-Discovery-ml — HIV_active prediction from SMILES

Predicts `HIV_active` (target) from `smiles` (input). Leakage column `activity` is dropped; `random_state=42`;
class imbalance is ~27.5:1, so we report **PR-AUC** and **Balanced Accuracy** alongside ROC-AUC.

## 1. Setup
```bash
git clone https://github.com/AmrSultan9/Drug-Discovery-ml && cd Drug-Discovery-ml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
(RDKit is used for Morgan fingerprints + descriptors; a TF-IDF fallback exists if it is unavailable.)

## 2. Reproduce the evaluation
```bash
python make_demo_artifacts.py     # trains a baseline, tunes threshold on validation, writes reports/ + models/
```
Outputs in `reports/`: `*_pr_curve.png`, `*_roc_curve.png`, `*_confusion_matrices.png` (0.50 vs tuned threshold),
`*_metrics.csv` (Accuracy, Balanced Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC).

Evaluate any model's test predictions:
```python
from src.evaluation import evaluate_model, tune_threshold
thr = tune_threshold(y_val, p_val)                         # tune on validation, never on test
evaluate_model(y_test, p_test, threshold=thr, out_dir="reports", model_name="champion")
```
Or from the CLI: `python -m src.evaluation preds.csv --threshold 0.23 --name champion` (CSV columns `y_true,y_prob`).

## 3. Launch the screening demo
```bash
streamlit run app.py
```
Open http://localhost:8501, then paste SMILES (one per line) or upload a CSV with a `smiles` column, press
**Run screening**, and view probability, Active/Inactive class, and a ranked Top-N table with CSV download.
The decision threshold and N can be changed in the sidebar.

The app loads (via `joblib`): `models/champion_model.joblib`, `models/featurizer_bundle.joblib`, and optionally
`models/threshold.txt`. To use the team's real champion, save it in the same format:
```python
joblib.dump(champion, "models/champion_model.joblib")
joblib.dump(bundle,   "models/featurizer_bundle.joblib")   # bundle from featurize_and_scale (fit on train only)
open("models/threshold.txt", "w").write(str(tuned_threshold))
```
Paths can be overridden with `MODEL_PATH`, `BUNDLE_PATH`, `THRESHOLD_PATH` environment variables.

## 4. Project layout
| Path | Purpose |
|---|---|
| `src/config.py` | Shared constants (`SMILES_COL`, `TARGET_COL`, `LEAKAGE_COLS`, `RANDOM_STATE`) |
| `src/featurization.py` | Morgan fingerprints + scaled descriptors (scaler fit on train only) |
| `src/pipeline_stubs.py` | Shared interface incl. `predict_candidates(model, compounds_df, top_n=10)` |
| `src/evaluation.py` | Metrics, PR/ROC curves, confusion matrices |
| `app.py` | Streamlit screening app |

## 5. Branch / PR rules
Work only on your own branch and open a Pull Request into `main`; never push directly to `main`.
