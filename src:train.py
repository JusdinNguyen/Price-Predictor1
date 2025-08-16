import argparse, json, pathlib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump

FEATURE_EXCLUDE = {'Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 'target_next_log_return'}

def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    n = len(df)
    cut = int(n * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    # Directional accuracy: sign match on returns
    dir_acc = float((np.sign(y_true) == np.sign(y_pred)).mean())
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Directional_Accuracy': dir_acc}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--infile', required=True)
    ap.add_argument('--model_out', default='models/model.joblib')
    ap.add_argument('--report_out', default='reports/metrics.json')
    args = ap.parse_args()

    df = pd.read_csv(args.infile, parse_dates=['Date'])
    feature_cols = [c for c in df.columns if c not in FEATURE_EXCLUDE]
    X = df[feature_cols].values
    y = df['target_next_log_return'].values

    train_df, test_df = time_split(df, test_frac=0.2)
    X_train, y_train = train_df[feature_cols].values, train_df['target_next_log_return'].values
    X_test, y_test = test_df[feature_cols].values, test_df['target_next_log_return'].values

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate(y_test, y_pred)

    # Save model and metadata
    pathlib.Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    dump({'model': model, 'features': feature_cols}, args.model_out)

    pathlib.Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_out, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model -> {args.model_out}")
    print(f"Metrics -> {args.report_out}: {json.dumps(metrics, indent=2)}")

if __name__ == '__main__':
    main()