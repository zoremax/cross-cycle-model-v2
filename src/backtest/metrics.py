"""回测绩效指标（月度收益序列，单位：小数）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cum_wealth(ret: pd.Series) -> pd.Series:
    return (1.0 + ret.fillna(0.0)).cumprod()


def max_drawdown(ret: pd.Series) -> float:
    w = cum_wealth(ret)
    return float((w / w.cummax() - 1.0).min())


def summarize(ret: pd.Series, rf: pd.Series | float = 0.0, periods: int = 12) -> dict:
    r = ret.dropna()
    if len(r) == 0:
        return {}
    rf_s = pd.Series(rf, index=r.index) if isinstance(rf, pd.Series) else pd.Series(rf, index=r.index)
    excess = r - rf_s
    ann_ret = float((1.0 + r).prod() ** (periods / len(r)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods))
    sharpe = float(excess.mean() / excess.std(ddof=1) * np.sqrt(periods)) if excess.std(ddof=1) > 0 else 0.0
    return {
        "n": len(r),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_drawdown(r),
        "win_rate": float((r > 0).mean()),
        "calmar": ann_ret / abs(max_drawdown(r)) if max_drawdown(r) < 0 else np.nan,
    }


def tstat(x: pd.Series) -> float:
    s = x.dropna()
    if len(s) < 3 or s.std(ddof=1) == 0:
        return 0.0
    return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))


def turnover(weights: pd.DataFrame) -> pd.Series:
    """月度单边换手率：sum(|w_t - w_{t-1}|)/2。"""
    return weights.diff().abs().sum(axis=1) / 2.0
