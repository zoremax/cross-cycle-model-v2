"""实证 03：用 SEC EDGAR 严格 PIT 基本面检验「扩张」的正确定义。

检验 SPEC v1 §4.3 的 8 条判别中可用 XBRL 直接量化的 4 条：
  行业/公司营收增速、Capex 增速、利润率趋势、资产增长（投资异象对照）
并比较三种「扩张」定义对未来 12 个月收益的区分度：
  A) 纯 Capex 增速 > 0（SPEC v1 口径）
  B) 营收增速 > 0 且毛利率上升（盈利扩张）
  C) 营收增速 > 0 且毛利率上升 且 前期 Capex/营收低于自身中位数（供给出清后扩张）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.sec_edgar import build_panel, load_tickers
from src.data.prices import load_monthly
from src.backtest.metrics import summarize, tstat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# 覆盖 11 个 Ken French 行业的代表性大盘股（均有 10 年以上 10-K 历史）
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "INTC", "AMD", "QCOM", "AVGO", "MU", "AMAT", "LRCX",
    "XOM", "CVX", "COP", "SLB", "EOG",
    "CAT", "DE", "GE", "HON", "BA", "UNH", "JNJ", "PFE", "LLY", "MRK",
    "JPM", "BAC", "GS", "WMT", "COST", "NKE", "SBUX", "PG", "KO",
    "NEE", "DUK", "SO", "TSLA", "F", "GM",
]


def main() -> None:
    asof_dates = [f"{y}-01-01" for y in range(2016, 2027)]
    panel = build_panel(UNIVERSE, asof_dates, throttle=0.15)
    panel.to_csv(OUT / "sec_pit_fundamentals.csv", index=False)
    print("PIT 基本面面板:", panel.shape, flush=True)

    df = panel.sort_values(["ticker", "asof"]).copy()
    df["year"] = pd.to_datetime(df["asof"]).dt.year
    for col in ["rev", "capex", "gp", "op", "ni", "assets", "equity", "gross_margin", "capex_to_rev", "roe"]:
        df[f"{col}_yoy"] = df.groupby("ticker")[col].pct_change()
    df["gm_chg"] = df.groupby("ticker")["gross_margin"].diff()
    df["capex_to_rev_med"] = df.groupby("ticker")["capex_to_rev"].transform(
        lambda s: s.expanding(min_periods=3).median()
    )
    df["capex_discipline"] = df["capex_to_rev"] <= df["capex_to_rev_med"]
    df["fwd12"] = np.nan

    # 未来 12 个月个股收益（用上一自然年 12 月至当年 12 月；近似对齐 asof 年初）
    for t, grp in df.groupby("ticker"):
        try:
            r = load_monthly(t)
        except FileNotFoundError:
            continue
        for _, row in grp.iterrows():
            y = int(row["year"])
            start = pd.Timestamp(f"{y-1}-12-31")
            end = pd.Timestamp(f"{y}-12-31")
            seg = r.loc[(r.index > start) & (r.index <= end)]
            if len(seg) >= 10:
                df.loc[row.name, "fwd12"] = float((1 + seg).prod() - 1)

    d = df.dropna(subset=["fwd12", "rev_yoy", "capex_yoy"]).copy()
    d["A_capex_up"] = d["capex_yoy"] > 0
    d["B_profit_exp"] = (d["rev_yoy"] > 0) & (d["gm_chg"] > 0)
    d["C_cleared_exp"] = d["B_profit_exp"] & d["capex_discipline"]
    d["D_capex_up_gm_down"] = (d["capex_yoy"] > 0) & (d["gm_chg"] < 0)

    res = {"n_obs": len(d), "n_tickers": int(d["ticker"].nunique()), "years": [int(d.year.min()), int(d.year.max())]}
    for name, col in [("A_纯Capex增速>0(SPECv1)", "A_capex_up"),
                      ("B_营收增+毛利率升", "B_profit_exp"),
                      ("C_盈利扩张+Capex纪律", "C_cleared_exp"),
                      ("D_Capex增但毛利率降", "D_capex_up_gm_down")]:
        yes = d.loc[d[col], "fwd12"]
        no = d.loc[~d[col], "fwd12"]
        res[name] = {
            "n_yes": int(len(yes)), "mean_yes": float(yes.mean()), "mean_no": float(no.mean()),
            "spread": float(yes.mean() - no.mean()), "t": tstat(yes - no.mean()) if len(yes) > 2 else 0.0,
            "win_yes": float((yes > 0).mean()),
        }
    # 连续变量相关性
    res["corr_with_fwd12"] = {
        c: float(d[[c, "fwd12"]].dropna().corr().iloc[0, 1])
        for c in ["rev_yoy", "capex_yoy", "gm_chg", "capex_to_rev", "roe", "gross_margin"]
    }
    (OUT / "exp03_sec_fundamentals.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps(res, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
