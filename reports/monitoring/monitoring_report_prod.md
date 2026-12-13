# Monitoring report (prod)

Generated 2026-12-13T22:18:12+00:00 on 500 logged predictions (reference: 532 rows, test set).

**Status: retraining recommended**

Reasons:
- data drift on ['auto_renew', 'activity_pct', 'activity_trend'] (share 43% >= 30%)
- live ROC-AUC 0.559 < 0.65

## Data drift

| Feature | PSI | KS p-value | Reference mean | Current mean | Drift |
|---|---|---|---|---|---|
| tenure_days | 0.0005 | 1.0 | 330.9117 | 329.202 |  |
| price_pct | 0.0009 | 1.0 | 0.5012 | 0.4965 |  |
| auto_renew | 0.868 | 5.28e-47 | 0.7594 | 0.312 | yes |
| n_cancellations | 0.0 | 1.0 | 0.2387 | 0.236 |  |
| activity_pct | 5.4474 | 7.63e-128 | 0.5979 | 0.186 | yes |
| activity_trend | 3.9922 | 8.91e-126 | 1.3025 | 0.5252 | yes |
| discount_ratio | 0.0005 | 1.0 | 0.0771 | 0.0786 |  |

Drift share: 0.429 (threshold 0.3). Prediction PSI: 1.4643. Predicted churn rate 0.812 vs 0.0639 in the reference.

## Live performance

| Metric | Value |
|---|---|
| roc_auc | 0.5593 |
| pr_auc | 0.5143 |
| f1 | 0.6213 |
| precision | 0.4839 |
| recall | 0.8678 |
| actual_churn_rate | 0.4601 |
| n | 263 |

Evidently report: reports/monitoring/evidently_prod.html
