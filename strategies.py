"""Each strategy returns a 0/1 series using only data up to that day."""
import pandas as pd


def sma_cross(df, fast, slow):
    c = df["Close"]
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(int)


def mean_reversion(df, window, entry_z):
    """Buy when close is entry_z std devs below its mean; exit at the mean."""
    c = df["Close"]
    z = (c - c.rolling(window).mean()) / c.rolling(window).std()
    pos, out = 0, []
    for v in z:
        if v < -entry_z:
            pos = 1
        elif v >= 0:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=df.index)


def buy_hold(df):
    return pd.Series(1, index=df.index)


GRIDS = {
    "sma": (sma_cross, [{"fast": f, "slow": s} for f in (10, 20, 50) for s in (50, 100, 200) if f < s]),
    "meanrev": (mean_reversion, [{"window": w, "entry_z": z} for w in (10, 20, 50) for z in (1.0, 1.5, 2.0)]),
}
