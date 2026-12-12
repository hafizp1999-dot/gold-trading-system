"""Convert minute XAUUSD bars (datetime,<open>,<high>,<low>,<close>,...) to H1 with a fixed 0.30 USD spread.

Used for the public dataset https://huggingface.co/datasets/Pcitycrypto/xauusd (CC-BY-4.0):
  curl -L -o XAUUSD_1m.csv https://huggingface.co/datasets/Pcitycrypto/xauusd/resolve/main/XAUUSD_1m.csv
  python tools/minute_to_h1.py XAUUSD_1m.csv data/XAUUSD_H1.csv
"""
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
df.columns = [c.strip("<>").lower() for c in df.columns]
df.index = pd.to_datetime(df["datetime"])
df = df[["open", "high", "low", "close"]].astype(float)
df = df[~df.index.duplicated(keep="first")].sort_index()
h1 = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
h1["spread"] = 0.30
h1.index.name = "time"
h1.round(2).to_csv(dst)
print(len(df), "minute bars ->", len(h1), "H1 bars", h1.index[0], "->", h1.index[-1])
