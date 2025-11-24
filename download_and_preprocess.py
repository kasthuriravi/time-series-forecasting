
#!/usr/bin/env python3
\"\"\"Download and preprocess a standard dataset (default: sunspots from statsmodels).
Creates sliding windows for supervised learning and saves to data/ as npz files.\"\"\"
import argparse, os, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

def load_sunspots():
    import statsmodels.api as sm
    data = sm.datasets.sunspots.load_pandas().data
    # dataset has YEAR and SUNACTIVITY columns; we'll use SUNACTIVITY as univariate series
    series = data['SUNACTIVITY'].astype(float).values
    return series

def create_windows(series, input_len=36, output_len=12, stride=1):
    X, y = [], []
    for i in range(0, len(series) - input_len - output_len + 1, stride):
        X.append(series[i:i+input_len])
        y.append(series[i+input_len:i+input_len+output_len])
    return np.array(X), np.array(y)

def main(dataset='sunspots', input_len=36, output_len=12):
    os.makedirs('data', exist_ok=True)
    if dataset == 'sunspots':
        series = load_sunspots()
    else:
        raise ValueError('Only sunspots supported in this script.')
    # simple scaling
    scaler = StandardScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1,1)).flatten()
    X, y = create_windows(series_scaled, input_len=input_len, output_len=output_len)
    # split 70/15/15 (train/val/test)
    n = len(X)
    train_end = int(n*0.7)
    val_end = int(n*0.85)
    np.savez('data/sunspots_windows.npz', X=X, y=y, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
    print('Saved data/sunspots_windows.npz with shapes:', X.shape, y.shape)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='sunspots')
    p.add_argument('--input_len', type=int, default=36)
    p.add_argument('--output_len', type=int, default=12)
    args = p.parse_args()
    main(dataset=args.dataset, input_len=args.input_len, output_len=args.output_len)
