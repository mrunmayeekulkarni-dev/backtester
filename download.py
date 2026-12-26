import sys
import yfinance as yf

symbol = sys.argv[1] if len(sys.argv) > 1 else "NIFTYBEES.NS"
df = yf.download(symbol, period="10y", auto_adjust=True, multi_level_index=False)
if df.empty:
    sys.exit("No data returned")
df.to_csv("data.csv", index_label="Date")
print(len(df), "rows saved to data.csv")
