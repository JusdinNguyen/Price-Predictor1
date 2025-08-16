import argparse
import pandas as pd
import yfinance as yf

def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    df = df.reset_index().rename(columns=str.capitalize)  # Date, Open, High, Low, Close, Volume
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ticker', required=True)
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--out', default='data/raw.csv')
    args = ap.parse_args()

    df = download(args.ticker, args.start, args.end)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")

if __name__ == "__main__":
    main()