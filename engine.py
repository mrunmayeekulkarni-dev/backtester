"""Long-only, single-asset daily backtester."""
import numpy as np
import pandas as pd


def backtest(df, signal, capital=100_000.0, fee_bps=10.0, slip_bps=5.0):
    """signal[t] (0 or 1) is decided at close t and traded at open t+1."""
    fee, slip = fee_bps / 1e4, slip_bps / 1e4
    cash, shares = capital, 0
    equity, trades = [capital], []
    target = signal.to_numpy()
    for i in range(1, len(df)):
        o, c = df["Open"].iat[i], df["Close"].iat[i]
        want = target[i - 1]
        if want == 1 and shares == 0:
            price = o * (1 + slip)
            qty = int(cash // (price * (1 + fee)))
            if qty:
                cash -= qty * price * (1 + fee)
                shares = qty
                trades.append((df.index[i], "BUY", qty, price))
        elif want == 0 and shares > 0:
            price = o * (1 - slip)
            cash += shares * price * (1 - fee)
            trades.append((df.index[i], "SELL", shares, price))
            shares = 0
        equity.append(cash + shares * c)
    return pd.Series(equity, index=df.index), trades


def metrics(equity, trades):
    r = equity.pct_change().dropna()
    years = len(r) / 252
    sd = r.std()
    return {
        "total_return": equity.iloc[-1] / equity.iloc[0] - 1,
        "cagr": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
        "volatility": sd * np.sqrt(252),
        "sharpe_rf0": r.mean() / sd * np.sqrt(252) if sd > 0 else 0.0,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "orders": len(trades),
    }
