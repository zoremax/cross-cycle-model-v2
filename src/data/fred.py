"""FRED 数据加载与保守 Point-in-Time 对齐。

⚠️ 关键限制：fredgraph.csv 返回「截至今日的最新修订值」，不是初值。
严格 PIT 应改用 ALFRED vintages（alfred.stlouisfed.org）。本模块采用
「保守发布滞后」近似，避免把当月数据当成当日已知：
  日频/周频 -> 1 天；月频 -> 35 天；季频 -> 95 天。
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FRED_DIR = DATA_DIR / "fred"

DAILY = {
    "DFF", "GS10", "GS2", "T10Y2Y", "BAMLH0A0HYM2", "VIXCLS",
    "ICSA", "DTWEXBGS", "SP500", "BAA10Y", "WALCL", "T10YIE",
}
QUARTERLY = {"GDPC1"}
MONTHLY_LAG = 35
DAILY_LAG = 1
QUARTERLY_LAG = 95


def load_series(sid: str) -> pd.Series:
    p = FRED_DIR / f"{sid}.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少 FRED 序列 {sid}，请先运行 scripts/fetch_all.py")
    df = pd.read_csv(p)
    col = df.columns[1]
    s = pd.to_numeric(df[col], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.rename(sid)


def load_all() -> pd.DataFrame:
    meta = json.loads((FRED_DIR / "meta.json").read_text()) if (FRED_DIR / "meta.json").exists() else {}
    out = {}
    for sid in meta:
        try:
            out[sid] = load_series(sid)
        except Exception:  # noqa: BLE001
            continue
    return pd.DataFrame(out).sort_index()


def apply_publish_lag(df: pd.DataFrame, asof: pd.Timestamp) -> pd.Series:
    """给定决策日 asof，返回当时「保守可得」的各序列最新值。"""
    res = {}
    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        lag = QUARTERLY_LAG if col in QUARTERLY else (DAILY_LAG if col in DAILY else MONTHLY_LAG)
        s = s[s.index <= asof - pd.Timedelta(days=lag)]
        res[col] = s.iloc[-1] if len(s) else float("nan")
    return pd.Series(res, name=asof)


def pit_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """将日/月/季混合面板对齐到月末决策日（仅使用已过发布滞后的观测）。"""
    months = pd.date_range(df.index.min(), df.index.max(), freq="ME")
    return pd.DataFrame([apply_publish_lag(df, d) for d in months], index=months)


if __name__ == "__main__":
    raw = load_all()
    pit = pit_monthly(raw)
    print("FRED raw:", raw.shape, "PIT月度:", pit.shape)
    print(pit.loc["2024-01-01":].round(2).to_string())
