import argparse, json, math
import pandas as pd
import numpy as np
import yfinance as yf
from joblib import load
from .features import build_features

def load_model(path):
    obj = load(path)
    return obj['model'], obj['features']

def fetch_latest_features(ticker: str, lookback_years: int = 3) -> pd.DataFrame:
    # Pull enough history to compute indicators
    df = yf.download(ticker, period=f'{lookback_years}y', interval='1d', auto_adjust=True, progress=False)
    df = df.reset_index().rename(columns=str.capitalize)
    feats = build_features(df)
    return feats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ticker', required=True)
    ap.add_argument('--model', required=True, help='Path to joblib model created by src.train')
    args = ap.parse_args()

    model, feature_cols = load_model(args.model)
    feats = fetch_latest_features(args.ticker)

    X_latest = feats[feature_cols].iloc[[-1]].values
    pred_next_log_return = float(model.predict(X_latest)[0])

    # derive next day's close from last close
    last_close = float(feats['Close'].iloc[-1])
    pred_next_close = math.exp(math.log(last_close) + pred_next_log_return)

    out = {
        'ticker': args.ticker,
        'as_of_date': str(feats['Date'].iloc[-1].date()),
        'last_close': last_close,
        'pred_next_log_return': pred_next_log_return,
        'pred_next_close': pred_next_close
    }
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()