# Price Predictor (Python)

A minimal, **GitHub-ready** price prediction project using Python. It fetches historical prices with `yfinance`, builds technical features, and trains a regression model (scikit-learn) to predict the **next-day return** and **next-day close**.

## Quickstart

```bash
# 1) Create & activate a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Download data
python -m src.data --ticker AAPL --start 2015-01-01 --end 2025-08-16 --out data/raw.csv

# 4) Build features
python -m src.features --infile data/raw.csv --outfile data/features.csv

# 5) Train & evaluate
python -m src.train --infile data/features.csv --model_out models/model.joblib --report_out reports/metrics.json

# 6) Predict next-day for latest available date
python -m src.predict --ticker AAPL --model models/model.joblib
```

## What it does

- **Data**: pulls daily OHLCV from Yahoo Finance via `yfinance`
- **Features**: moving averages, RSI(14), rolling volatility, MACD, lagged returns
- **Target**: next-day log return (regression) + derived next-day close
- **Model**: `RandomForestRegressor` (no scaling needed), easy to swap
- **Metrics**: MAE, RMSE, R², and directional accuracy

## Project structure

```
price-predictor-python/
├── src/
│   ├── data.py         # download & cache raw data
│   ├── features.py     # engineer technical indicators
│   ├── train.py        # train/test split, fit model, save artifacts
│   └── predict.py      # load model, fetch latest data, predict next-day
├── data/               # raw & features (gitignored)
├── models/             # saved model (gitignored)
├── reports/            # metrics, plots (gitignored)
├── requirements.txt
├── .gitignore
├── LICENSE (MIT)
└── README.md
```

## Notes

- No API keys needed; Yahoo Finance rate limits may apply.
- This is an educational baseline; for production, consider **walk-forward validation**, **hyperparameter tuning**, and **feature importance** analysis.
- Swap the ticker to any symbol supported by Yahoo (e.g., `SPY`, `MSFT`).