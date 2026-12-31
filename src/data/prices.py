"""Yahoo Finance ETF 月度价格/收益加载（含分红调整）。"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

PRICE_DIR = Path(__file__).resolve().parents[2] / "data" / "prices"


def load_monthly(ticker: str) -> pd.Series:
    p = PRICE_DIR / f"{ticker}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    px = df["adj_close"].dropna()
    px.index = pd.to_datetime(px.index).normalize()
    ret = px.groupby(px.index + pd.offsets.MonthEnd(0)).last().pct_change().dropna()
    return ret.rename(ticker)


def load_panel(tickers: list[str]) -> pd.DataFrame:
    cols = {}
    for t in tickers:
        try:
            cols[t] = load_monthly(t)
        except FileNotFoundError:
            continue
    return pd.DataFrame(cols).dropna(how="all")
