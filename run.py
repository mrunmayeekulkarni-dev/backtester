import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import backtest, metrics
from strategies import GRIDS, buy_hold


def load(path):
    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    df = df[["Open", "Close"]].dropna()
    if df.index.duplicated().any() or (df <= 0).any().any():
        raise ValueError("Duplicate dates or non-positive prices in data")
    if len(df) < 500:
        raise ValueError("Need at least 500 daily rows")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--strategy", choices=GRIDS, default="sma")
    p.add_argument("--fee-bps", type=float, default=10)
    p.add_argument("--slip-bps", type=float, default=5)
    a = p.parse_args()
    df = load(a.csv)
    split = int(len(df) * 0.7)
    cost = dict(fee_bps=a.fee_bps, slip_bps=a.slip_bps)
    fn, grid = GRIDS[a.strategy]

    # Parameters are chosen on the training period only.
    train = df.iloc[:split]
    def score(params):
        return metrics(*backtest(train, fn(train, **params), **cost))["sharpe_rf0"]
    best = max(grid, key=score)

    # Signals use full history for warm-up; rolling windows only look backwards.
    sig = fn(df, **best)
    test = df.iloc[split - 1:]
    runs = {
        "train": backtest(train, sig.iloc[:split], **cost),
        "test": backtest(test, sig.iloc[split - 1:], **cost),
        "test buy&hold": backtest(test, buy_hold(test), **cost),
    }
    print("Best params on train:", best, f"(tried {len(grid)})")
    print(pd.DataFrame({k: metrics(*v) for k, v in runs.items()}).round(3).to_string())

    plt.figure(figsize=(9, 4))
    plt.plot(runs["test"][0], label=a.strategy)
    plt.plot(runs["test buy&hold"][0], label="buy & hold")
    plt.title("Out-of-sample equity")
    plt.legend()
    plt.tight_layout()
    plt.savefig("equity.png")


if __name__ == "__main__":
    main()
