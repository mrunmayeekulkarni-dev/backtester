import math

import pandas as pd
import streamlit as st
import yfinance as yf

from engine import backtest, metrics
from strategies import GRIDS, buy_hold

st.set_page_config(page_title="Daily backtester")
st.title("Daily backtester")


@st.cache_data(ttl=3600)
def get_data(symbol):
    df = yf.download(symbol, period="10y", auto_adjust=True, multi_level_index=False, progress=False)
    if df.empty:
        return df
    df = df[["Open", "Close"]].dropna()
    for i in range(len(df) - 1, 0, -1):
        r = df["Close"].iloc[i] / df["Close"].iloc[i - 1]
        if r < 0.2 or r > 5:
            df.iloc[:i] *= 10.0 ** round(math.log10(r))
    off = 10.0 ** (df["Open"] / df["Close"]).map(math.log10).round()
    df["Open"] /= off
    return df


symbol = st.text_input("Yahoo symbol", "NIFTYBEES.NS").strip().upper()
name = st.selectbox("Strategy", list(GRIDS))
fee = st.number_input("Fee (bps per order)", 0.0, 100.0, 10.0)
slip = st.number_input("Slippage (bps per order)", 0.0, 100.0, 5.0)

try:
    df = get_data(symbol)
except Exception as e:
    st.error(f"Download failed: {e}")
    st.stop()
if len(df) < 500:
    st.error("Could not get at least 500 daily rows. Check the symbol or try again later.")
    st.stop()

split = int(len(df) * 0.7)
cost = dict(fee_bps=fee, slip_bps=slip)
fn, grid = GRIDS[name]
train = df.iloc[:split]
best = max(grid, key=lambda p: metrics(*backtest(train, fn(train, **p), **cost))["sharpe_rf0"])
sig = fn(df, **best)
test = df.iloc[split - 1:]
runs = {
    "train": backtest(train, sig.iloc[:split], **cost),
    "test": backtest(test, sig.iloc[split - 1:], **cost),
    "test buy & hold": backtest(test, buy_hold(test), **cost),
}

st.write(f"Best parameters on training data ({len(grid)} tried):", best)
st.dataframe(pd.DataFrame({k: metrics(*v) for k, v in runs.items()}).round(3))
st.subheader("Out-of-sample equity")
st.line_chart(pd.DataFrame({name: runs["test"][0], "buy & hold": runs["test buy & hold"][0]}))
st.caption("Educational only, not investment advice. Yahoo data is unofficial. "
           "Changing settings after seeing test results makes them no longer out of sample.")