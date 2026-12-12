"""Load and validate XAUUSD OHLC bars.

Accepted inputs (CSV):
  * MetaTrader 5 "Export bars" format (tab separated):
      <DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>
  * Generic: columns time,open,high,low,close[,spread]

Prices are BID prices. `spread` is in price units (USD per oz) after loading.
Every data problem raises DataError with the exact rows at fault.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class DataError(ValueError):
    pass


REQUIRED = ["open", "high", "low", "close"]


def load_bars(path: str | Path, point: float = 0.01, default_spread: float | None = None) -> pd.DataFrame:
    """Load bars from CSV into a DataFrame indexed by UTC timestamp.

    point: size of one MT5 point for XAUUSD (0.01 for 2-decimal brokers).
           The MT5 <SPREAD> column is in points and is converted with it.
    default_spread: spread in USD used when the file has no spread column.
           Required in that case: we never guess a spread silently.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"Data file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as fh:
        head = fh.readline()

    if "<DATE>" in head.upper():
        raw = pd.read_csv(path, sep="\t")
        raw.columns = [c.strip("<>").lower() for c in raw.columns]
        if "time" in raw.columns:
            ts = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
        else:  # daily bars have no TIME column
            ts = pd.to_datetime(raw["date"], format="%Y.%m.%d")
        df = raw[REQUIRED].astype(float).copy()
        df.index = ts
        if "spread" in raw.columns:
            df["spread"] = raw["spread"].astype(float).to_numpy() * point
    else:
        sep = "\t" if "\t" in head else ","
        raw = pd.read_csv(path, sep=sep)
        raw.columns = [c.strip().lower() for c in raw.columns]
        tcol = next((c for c in ("time", "datetime", "date", "timestamp") if c in raw.columns), None)
        if tcol is None:
            raise DataError(f"No time column in {path}. Columns found: {list(raw.columns)}")
        missing = [c for c in REQUIRED if c not in raw.columns]
        if missing:
            raise DataError(f"Missing columns {missing} in {path}")
        df = raw[REQUIRED].astype(float).copy()
        df.index = pd.to_datetime(raw[tcol])
        if "spread" in raw.columns:
            df["spread"] = raw["spread"].astype(float).to_numpy()

    df.index.name = "time"
    if "spread" not in df.columns:
        if default_spread is None:
            raise DataError(
                f"{path} has no spread column. Set data.default_spread in config.yaml "
                "(typical XAUUSD spread is 0.20-0.40 USD)."
            )
        df["spread"] = float(default_spread)

    validate_bars(df)
    return df


def validate_bars(df: pd.DataFrame) -> None:
    problems = []
    if df.empty:
        raise DataError("No bars loaded.")
    if df[REQUIRED + ["spread"]].isna().any().any():
        bad = df[df[REQUIRED + ["spread"]].isna().any(axis=1)].index[:5].tolist()
        problems.append(f"NaN values at {bad}")
    if df.index.duplicated().any():
        problems.append(f"Duplicate timestamps: {df.index[df.index.duplicated()][:5].tolist()}")
    if not df.index.is_monotonic_increasing:
        problems.append("Timestamps are not sorted ascending")
    hl = df["high"] < df["low"]
    if hl.any():
        problems.append(f"high < low at {df.index[hl][:5].tolist()}")
    out = (df["open"] > df["high"]) | (df["open"] < df["low"]) | (df["close"] > df["high"]) | (df["close"] < df["low"])
    if out.any():
        problems.append(f"open/close outside high-low at {df.index[out][:5].tolist()}")
    if (df[REQUIRED] <= 0).any().any():
        problems.append("Non-positive prices found")
    if (df["spread"] < 0).any():
        problems.append("Negative spread found")
    if problems:
        raise DataError("Bad bar data:\n  " + "\n  ".join(problems))


def data_summary(df: pd.DataFrame) -> dict:
    step = df.index.to_series().diff().mode()
    return {
        "bars": len(df),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "timeframe": str(step.iloc[0]) if len(step) else "n/a",
        "median_spread": float(np.median(df["spread"])),
        "first_close": float(df["close"].iloc[0]),
        "last_close": float(df["close"].iloc[-1]),
    }
