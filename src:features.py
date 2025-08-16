import argparse
import pandas as pd
import numpy as np
from .utils import rsi, macd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['log_return'] = np.log(out['Close']).diff()

    # Moving averages
    for w in [5, 10, 20, 50]:
        out[f'sma_{w}'] = out['Close'].rolling(w).mean()
        out[f'ema_{w}'] = out['Close'].ewm(span=w, adjust=False).mean()

    # RSI and MACD
    out['rsi_14'] = rsi(out['Close'], 14)
    macd_df = macd(out['Close'])
    out = out.join(macd_df)

    # Rolling volatility
    out['roll_vol_10'] = out['log_return'].rolling(10).std()

    # Lag features
    for l in [1, 2, 3, 5]:
        out[f'lag_ret_{l}'] = out['log_return'].shift(l)

    # Target: next-day log return and next-day close (derived later)
    out['target_next_log_return'] = out['log_return'].shift(-1)

    # Drop warmup NA rows
    out = out.dropna().reset_index(drop=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--infile', required=True, help='Path to raw CSV from src.data')
    ap.add_argument('--outfile', default='data/features.csv')
    args = ap.parse_args()

    df = pd.read_csv(args.infile, parse_dates=['Date'])
    feats = build_features(df)
    feats.to_csv(args.outfile, index=False)
    print(f"Saved features: {len(feats)} rows -> {args.outfile}")

if __name__ == '__main__':
    main()