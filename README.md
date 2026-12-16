# Predicting 90-day customer inactivity

**Who should an e-commerce team contact if it can reach 10% of recent buyers?** In a September 2011 backtest, logistic regression identified **201** shoppers who went inactive, compared with **173** for a simple recency rule at the same 277-person capacity. Whether outreach would bring any of those customers back requires a randomized test.

[Open the executed notebook](customer_churn.ipynb) · 10–15 minute review · All results and figures are saved.

## What the holdout showed

Of 2,768 eligible shoppers on September 1, 1,088 (39.3%) placed no qualifying order through November 29. Churn here means 90 days of inactivity. A customer may still return later.

| Model | ROC-AUC | Average precision | Precision | Recall | Brier ↓ | Precision in top 10% | Lift in top 10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recency | 0.657 | 0.543 | 0.509 | 0.658 | 0.240 | 62.5% | 1.59× |
| **Logistic regression** | **0.769** | **0.639** | **0.585** | **0.772** | **0.198** | **72.6%** | **1.85×** |
| XGBoost | 0.766 | 0.633 | 0.570 | 0.801 | 0.201 | 71.8% | 1.83× |

Precision and recall use a 0.50 probability threshold. The campaign columns use the 277 highest-risk customers. Lift divides their inactivity rate by the overall rate. Brier measures mean squared probability error.

**Use logistic regression to prioritize a pilot.** It led validation on Brier score and found two more inactive customers than XGBoost in the test list. The small difference on a single date favors keeping the simpler model. Its mean risk estimate was 48.5%, **9.2 percentage points above** observed inactivity. Check calibration across additional seasons before using the scores to forecast how many shoppers will return.

**Tailor the timing.** XGBoost's leading SHAP features were purchase days and average time between purchases. Among the 277 selected by logistic regression, 145 were still within their average interval, 109 had only one observed shopping day, and just 23 had exceeded their average. For 118 of the 145, the average rested on a single gap. Consider a complementary product recommendation after a first purchase and a loyalty reminder near a repeat buyer's usual return date. Test these messages against business as usual using randomized customer holdouts, 90-day repurchase and incremental contribution margin.

## Study design

- **Source** — Daqing Chen (2012), [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, [DOI](https://doi.org/10.24432/C5CG6D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This UK gift retailer serves many wholesalers. Before applying the approach elsewhere, check whether a 90-day window fits the retailer’s purchase cycles and include orders from all relevant sales channels.
- **Cleaning** — Reconciled 22,523 overlapping worksheet rows. Excluded anonymous transactions, cancellations, nonpositive quantities and prices, nonstandard product codes and exact duplicates. The resulting 36,594 orders represent gross merchandise purchases by 5,852 customers. Later refunds do not rewrite earlier behavior.
- **Features** — Score customers with a purchase in the prior 180 days. Measure recency, frequency, spend, average order value, product variety and changes over two 60-day periods. Use pre-cutoff history for observed tenure, purchase days, mean gap and relative wait.
- **Backtest** — Train quarterly from June 2010 through March 2011. Tune on June 2011, refit with validation data and evaluate on September 2011. No 90-day outcomes overlap. The notebook checks label maturity and rebuilds test features after removing all future transactions.

## Reproduce

Use Python 3.11. On macOS, install the OpenMP runtime with `brew install libomp` if needed by XGBoost.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab customer_churn.ipynb
```

Select the environment's Python kernel and run all cells. On first run, the notebook downloads the UCI archive to `data/online_retail_II.zip` and verifies its SHA-256 digest. Subsequent runs reuse that file. The raw data and virtual environment are excluded from version control.
