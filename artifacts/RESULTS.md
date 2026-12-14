# Model Family A - Results

- Training rows: 32901
- Negative class (0): 31747
- Positive class (1): 1154
- Negative/positive class ratio: 27.5104:1
- `test_raw.csv` was never used.

## Best model: Random Forest

- pr_auc: 0.483035 (std: 0.032453)
- roc_auc: 0.841649 (std: 0.029196)
- f1: 0.440942 (std: 0.015096)
- precision: 0.737596 (std: 0.013787)
- recall: 0.314549 (std: 0.013370)

## Cross-validation comparison

| model               |   pr_auc_mean |   pr_auc_std |   roc_auc_mean |   roc_auc_std |   f1_mean |    f1_std |   precision_mean |   precision_std |   recall_mean |   recall_std |
|:--------------------|--------------:|-------------:|---------------:|--------------:|----------:|----------:|-----------------:|----------------:|--------------:|-------------:|
| Random Forest       |      0.483035 |    0.0324532 |       0.841649 |     0.0291962 |  0.440942 | 0.0150962 |         0.737596 |       0.0137872 |      0.314549 |    0.0133698 |
| XGBoost             |      0.441736 |    0.0426552 |       0.819815 |     0.0216067 |  0.403331 | 0.0212588 |         0.311041 |       0.0113493 |      0.575351 |    0.0547433 |
| Logistic Regression |      0.315079 |    0.0354601 |       0.793113 |     0.0199463 |  0.278564 | 0.0182082 |         0.185915 |       0.0127783 |      0.557181 |    0.0431827 |
