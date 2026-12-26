import pandas as pd
from engine import backtest
from strategies import sma_cross, mean_reversion


def data(prices):
    return pd.DataFrame({"Open": prices, "Close": prices}, index=pd.bdate_range("2020-01-01", periods=len(prices)), dtype=float)


def test_trades_next_day():
    df = data([100, 110, 120])
    _, trades = backtest(df, pd.Series([0, 1, 1], index=df.index), fee_bps=0, slip_bps=0)
    assert trades[0][0] == df.index[2]


def test_costs_reduce_equity():
    df = data([100] * 4)
    eq, _ = backtest(df, pd.Series([1, 0, 0, 0], index=df.index))
    assert eq.iloc[-1] < eq.iloc[0]


def test_no_lookahead():
    df = data([100 + (i * 7) % 23 for i in range(100)])
    for fn, args in ((sma_cross, (5, 20)), (mean_reversion, (10, 1.0))):
        assert fn(df, *args).iloc[:60].equals(fn(df.iloc[:60], *args))
