# Daily backtester

    pip install -r requirements.txt
    python download.py NIFTYBEES.NS
    python run.py data.csv --strategy sma     # or meanrev
    pytest

**Question:** does a simple rule beat buy-and-hold after costs, out of sample?

**Method:** 70/30 time split; parameters picked by train Sharpe; orders fill at the next open.

**Result:** (fill in after running on real data)

**Limitations:** long-only, one asset, whole shares, idle cash earns nothing, Sharpe uses a zero
risk-free rate. Fee and slippage values are placeholders, not an actual broker's charges.
Yahoo data is unofficial and can contain errors. Re-running after seeing test results makes
the test period no longer out of sample.

## Web app

    streamlit run app.py
