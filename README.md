# Fraud Detection Under Class Imbalance

A cost-sensitive fraud detection model on highly imbalanced credit-card transactions. The focus is the real operations question: *at what threshold should we alert, given the cost of missed fraud vs. the cost of reviewing false alarms?*

---

## Problem

**Question.** At what threshold does a fraud model minimise total cost, including fraud losses and false alarms?

Accuracy is meaningless here: a model that flags nothing is 99.83% "accurate" while catching zero fraud. This project optimises for ranking quality (PR-AUC), precision at review capacity (top-k), and a dollar-cost threshold.

## Data

- **Source:** Kaggle / ULB "Credit Card Fraud Detection" (European cardholders, Sept 2013). Downloaded from the public TensorFlow mirror of the same dataset.
- **Size:** 284,807 transactions over ~2 days (48 hours), sorted by `Time`.
- **Fraud:** 492 cases (**0.173%**) — extreme class imbalance (579:1).
- **Features:** `V1`–`V28` (PCA-anonymised), `Time` (seconds from first tx), `Amount`. Target: `Class` (1 = fraud).
- **Split:** **temporal** — first 70% train (199,364 rows, 384 frauds) / last 30% test (85,443 rows, 108 frauds). Temporal split respects ordering and exposes drift (random split would leak time patterns).

> `V1`–`V28` are PCA components; raw merchant/identity features are unavailable, which limits interpretability and prevents feature-level leakage checks beyond Time/Amount.

## Approach

1. **Resampling comparison** (same model family, same temporal test set):
   - Class-weighted logistic regression (no resampling)
   - Random undersample (384:384)
   - Random oversample (198,980:198,980)
   - SMOTE-like oversample (linear interpolation of minority cases; no imblearn dependency)
2. **Model:** logistic regression (`max_iter=2000`, standardised features, fixed seed) — a transparent baseline suited to the anonymised feature space.
3. **Evaluation:** PR-AUC (primary), ROC-AUC, precision/recall at threshold 0.5 (shown to illustrate the accuracy trap) — **not accuracy**.
4. **Cost-sensitive threshold:** minimise `total_cost = missed_fraud_amount + (alerts * review_cost)` over thresholds.
5. **Operational view:** Precision@k / Recall@k for alert-queue capacity.

**Cost assumptions (scenario, currency units):** missed fraud loss = transaction `Amount`; review/false-alarm cost = 10 per alert. Swap in your chargeback + ops costs.

## Results

### 1) Resampling comparison (temporal holdout, 108 frauds)

| Strategy | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | Alerts @0.5 | FP @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| **SMOTE-like oversample (selected)** | **0.810** | **0.980** | 0.127 | 0.861 | 733 | 640 |
| Random oversample | 0.770 | 0.979 | 0.040 | 0.889 | 2,412 | 2,316 |
| Class-weighted (none) | 0.766 | 0.979 | 0.040 | 0.889 | 2,424 | 2,328 |
| Random undersample | 0.566 | 0.974 | 0.040 | 0.898 | 2,449 | 2,352 |

SMOTE-like oversampling gives the best PR-AUC (0.810) and, critically, far fewer false alarms at 0.5 (640 FP) than other strategies (~2,300+ FP) at similar recall. All models have ~0.98 ROC-AUC — ROC looks great even when precision is poor, which is why PR-AUC is the right metric here.

![PR curves](reports/figures/pr_curve_strategies.png)

### 2) The accuracy trap (why not accuracy)

At 0.173% fraud, a do-nothing model scores ~99.8% accuracy and catches 0 fraud (loss = 11,525 in missed fraud amount on the test set). The selected model at threshold 0.5 is "only" 99.23% accurate but catches 86% of frauds — accuracy hides the only thing that matters.

### 3) Cost-sensitive threshold (selected model)

`total_cost = missed_fraud_amount + alerts * 10`

| Policy | Threshold | Alerts | Precision | Recall | Missed fraud loss | Review cost | **Total cost** |
|---|---:|---:|---:|---:|---:|---:|---:|
| No alerts (approve all) | — | 0 | — | 0.0% | 11,525 | 0 | 11,525 |
| Default 0.5 | 0.50 | 733 | 0.127 | 86.1% | 2,481 | 7,330 | 9,811 |
| **Min-cost (recommended)** | **0.99** | **133** | **0.647** | **79.6%** | **2,536** | **1,330** | **3,866** |

**Recommended operating point: threshold = 0.99.** It minimises total cost (3,866 vs 11,525 do-nothing; -66%) and vs the naive 0.5 cutoff (-61%) by slashing false alarms (133 vs 733 alerts) while retaining 79.6% recall and 64.7% precision. The cost curve shows missed-fraud loss stays low until very high thresholds, while review cost dominates at low thresholds — so the optimum is a high, selective threshold.

![Cost threshold](reports/figures/cost_threshold.png)

> The exact threshold moves with `INVESTIGATION_COST` and the loss definition (chargeback vs. full amount). Re-run with your real costs.

### 4) Precision at top-k alerts (capacity planning)

| Top-k reviewed | Precision@k | Recall@k | Frauds caught | Fraud $ captured | $ capture rate |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.980 | 0.454 | 49 | 4,605 | 31.6% |
| 100 | 0.840 | 0.778 | 84 | 12,028 | 82.6% |
| 200 | 0.450 | 0.833 | 90 | 12,048 | 82.7% |
| 500 | 0.184 | 0.852 | 92 | 12,063 | 82.8% |
| 1000 | 0.094 | 0.870 | 94 | 12,103 | 83.1% |

If review capacity is 100 alerts/day, precision is 84% and you catch 78% of frauds (83% of fraud $). Past ~100 alerts precision collapses — a strong case for capacity-aware thresholding rather than a fixed 0.5.

![Precision at k](reports/figures/precision_at_k.png)

## Watch-outs

- **Accuracy trap.** 99.8% accuracy is achievable by predicting "not fraud" always. Reported PR-AUC, recall, precision@k, and $ cost instead.
- **Class imbalance.** 0.173% positive rate. Handled via resampling comparison + PR-AUC; never optimised on accuracy.
- **Temporal drift / leakage.** Data is time-ordered; a random split would leak future patterns. Used a chronological 70/30 split. Production should use rolling windows and monitor drift.
- **Anonymised features.** `V1`–`V28` are PCA components — no direct feature semantics or leakage audit possible; also limits explainability to stakeholders.
- **Cost assumptions are illustrative.** Real chargeback/liability, customer friction, and ops cost differ. Threshold must be recalibrated to real economics.
- **Label latency / base-rate shift.** Fraud labels arrive with delay in practice; the static test set overstates certainty.

## Project structure

```
Fraud-Detection-Under-Class-Imbalance/
├── README.md
├── requirements.txt
├── .gitignore
├── data/raw/creditcard.csv            # not committed (gitignored); see Reproduce
├── src/
│   └── fraud_detection.py             # end-to-end: split, resample, eval, cost, plots
├── outputs/
│   ├── summary.json
│   ├── strategy_metrics.csv
│   ├── cost_threshold.csv
│   ├── precision_at_k.csv
│   └── top_1000_alerts.csv
└── reports/
    └── figures/
        ├── pr_curve_strategies.png
        ├── cost_threshold.png
        └── precision_at_k.png
```

## Reproduce

```bash
pip install -r requirements.txt
# download data (144 MB) into data/raw/
curl -L -o data/raw/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
python src/fraud_detection.py
```

Runs on CPU. Regenerates `outputs/` and `reports/figures/` deterministically (fixed seed).

## Reference

Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE SSCI*. Dataset: ULB / Kaggle Credit Card Fraud Detection.
