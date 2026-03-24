# US Housing Price Predictor

A machine learning notebook that predicts whether US housing prices will rise over the next quarter, using macroeconomic indicators and Zillow housing data.

## Overview

This notebook combines Federal Reserve economic data with Zillow's housing datasets to build a Random Forest classifier. The model is backtested on historical data to evaluate how well economic indicators can predict near-term housing price direction.

## Data Requirements

| File | Description | Source |
|------|-------------|--------|
| `CPIAUCSL.csv` | US Consumer Price Index (inflation) | Federal Reserve (FRED) |
| `RRVRUSQ156N.csv` | Rental vacancy rate (quarterly) | Federal Reserve (FRED) |
| `MORTGAGE30US.csv` | 30-year mortgage interest rates (weekly) | Federal Reserve (FRED) |
| `Metro_median_sale_price_uc_sfrcondo_week.csv` | Median US home sale prices (weekly) | Zillow |
| `Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_month.csv` | Zillow Home Value Index (monthly) | Zillow |

## Methodology

### Feature Engineering
- Macroeconomic features: mortgage interest rate, rental vacancy rate, CPI
- Housing features: median sale price and Zillow Home Value Index, both **CPI-adjusted**
- Rolling 52-week ratio features for each predictor (current value / 1-year average)

### Target Variable
Binary classification: will the inflation-adjusted median sale price be **higher 13 weeks (one quarter) from now**?

### Model
`RandomForestClassifier` (scikit-learn) with `min_samples_split=10`.

### Backtesting
Walk-forward backtesting starting from week 260, stepping 52 weeks at a time — avoiding data leakage by only training on past data at each step.

## Notebook Structure

1. **Data Loading** — Load and concatenate FRED CSVs; load and reshape Zillow CSVs
2. **Merging** — Align all datasets on a common weekly datetime index
3. **CPI Adjustment** — Normalize price columns for inflation
4. **Target Creation** — Shift adjusted price forward 13 weeks; label up/down
5. **Baseline Model** — Backtest with base predictors; evaluate accuracy
6. **Feature Enrichment** — Add 52-week rolling ratio features
7. **Improved Model** — Rerun backtest with enriched feature set
8. **Visualization** — Scatter plot of predictions colored green/red by correctness
9. **Feature Importance** — Permutation importance across all predictors

## Requirements

```
pandas
scikit-learn
matplotlib
numpy
```

Install with:
```bash
pip install pandas scikit-learn matplotlib numpy
```

## Usage

```bash
jupyter notebook prices.ipynb
```

Run all cells in order. Ensure all five data files are present in the working directory before executing.
