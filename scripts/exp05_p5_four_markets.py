"""P5 四市场验证：CN/US/JP/HK 东财 PIT 宏观 ES + 跨市场组合回测。

严格遵循 SPEC_v2 红线：
  #6 无 PIT 宏观数据的市场不得进入 L0 打分（本脚本四市场均有真实 PUBLISH_DATE 或保守滞后）；
  #7 ES/PES 禁止用作仓位开关，只做持仓结构轻微倾斜；
  #5 同时披露参数敏感性与置换检验 p 值，不挑选最优参数。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.eastmoney_macro import load_all, pit_monthly
from src.features.country_es import country_es, es_table, ETF, COVERAGE_GRADE
from src.data.prices import load_monthly
from src.backtest.engine import (
    block_bootstrap_pvalue, permutation_pvalue, sensitivity_summary,
    cross_cycle_criteria, net_return,
)
from src.backtest.metrics import summarize, turnover, tstat
from src.features.expansion import rolling_z

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MARKETS = ["US", "CN", "JP", "HK"]
COST_BPS = 10.0


def fwd_ret(r: pd.Series, h: int) -> pd.Series:
    return (1 + r).rolling(h).apply(np.prod, raw=True).shift(-h) - 1


def main() -> None:
    long_df = load_all()
    months = pd.date_range("2008-01-31", "2026-11-30", freq="ME")
    panels = pit_monthly(long_df, months)
    es_d = country_es(panels)
    es = es_table(es_d)

    rets = pd.DataFrame({m: load_monthly(ETF[m]) for m in MARKETS}).reindex(months)
    rf = pd.Series(0.015 / 12, index=months)  # 四市场统一现金近似（保守）

    res = {
        "sample": [str(months.min().date()), str(months.max().date())],
        "n_months": len(months),
        "coverage": COVERAGE_GRADE,
        "pit_source": "Eastmoney datacenter PUBLISH_DATE(US/HK/JP) + 保守滞后(CN)",
        "n_pit_rows": int(len(long_df)),
        "es_predictivity": {},
    }
    for m in MARKETS:
        s = es[m].dropna()
        row = {"coverage": COVERAGE_GRADE[m], "n_es": len(s)}
        for h in [1, 3, 6, 12]:
            f = fwd_ret(rets[m], h)
            d = pd.concat([s.rename("sig"), f.rename("fwd")], axis=1).dropna()
            ic = float(d["sig"].corr(d["fwd"], method="spearman"))
            q70 = d["sig"].rolling(60, min_periods=24).quantile(0.7)
            q30 = d["sig"].rolling(60, min_periods=24).quantile(0.3)
            hi = d.loc[d["sig"] > q70, "fwd"]
            lo = d.loc[d["sig"] < q30, "fwd"]
            row[f"{h}M"] = {
                "n": len(d), "spearman_ic": ic,
                "top30_bot30": float(hi.mean() - lo.mean()),
                "t": tstat(hi - lo.mean()),
            }
        d6 = pd.concat([s.rename("sig"), fwd_ret(rets[m], 6).rename("fwd")], axis=1).dropna()
        row["perm_6M"] = permutation_pvalue(d6["sig"], d6["fwd"], block=6, n_perm=1000)
        res["es_predictivity"][m] = row

    # 跨市场 L0 组合：趋势 + 波动率目标 + 双闸门（美债 BAA10Y 作为全球信用代理）
    # ES 仅作为 ±20% 的结构倾斜，不做仓位开关（红线 #7）
    from src.data.fred import load_all as load_fred, pit_monthly as fred_pit
    fred = fred_pit(load_fred())
    credit = fred["BAA10Y"].reindex(months, method="ffill")
    dc = credit.diff(3)
    z = (dc - dc.rolling(60, min_periods=24).mean()) / dc.rolling(60, min_periods=24).std(ddof=1)
    credit_up = (z > 1.5).fillna(False)
    px = (1 + rets["US"].fillna(0.0)).cumprod()
    us_down = (px < px.rolling(12, min_periods=12).mean()).fillna(False)
    gate = pd.Series(1.0, index=months)
    gate[credit_up ^ us_down] = 0.6
    gate[credit_up & us_down] = 0.2

    mom12 = (1 + rets).rolling(12).apply(np.prod, raw=True) - 1
    trend_score = mom12.apply(lambda s: rolling_z(s, 60, 24))
    es_z = es.apply(lambda s: rolling_z(s, 60, 24))
    blend = (0.8 * trend_score + 0.2 * es_z).fillna(0.0)
    tilt = (1.0 + 0.25 * blend.clip(-1, 1)).clip(0.6, 1.3)
    raw_w = tilt.div(tilt.sum(axis=1), axis=0)
    # 单市场 ≤ 40%
    raw_w = raw_w.clip(upper=0.40)
    raw_w = raw_w.div(raw_w.sum(axis=1), axis=0)
    # 波动率目标（组合过去 12M 已实现波动）
    port_prev = (raw_w.shift(1) * rets).sum(axis=1)
    vol = port_prev.rolling(12, min_periods=6).std(ddof=1) * np.sqrt(12)
    k_vol = np.minimum(1.0, 0.12 / vol.replace(0, np.nan)).fillna(1.0).clip(0.2, 1.0)
    k_total = (k_vol * gate).shift(1).fillna(1.0)
    w = raw_w.mul(k_total, axis=0).shift(1).fillna(0.0)

    gross = (w * rets).sum(axis=1)
    net, cost = net_return(gross, w, cost_bps=COST_BPS, rf=rf)
    eq = rets.mean(axis=1)

    res["portfolio"] = {
        "four_market_v2": summarize(net, rf),
        "four_market_equal": summarize(eq, rf),
        "US_SPY": summarize(rets["US"], rf),
        "turnover_mean": float(turnover(w).mean()),
        "cost_drag_ann": float(cost.mean() * 12),
        "k_total_mean": float(k_total.mean()),
        "gate_lt1_share": float((gate < 1).mean()),
    }
    res["bootstrap_vs_equal"] = block_bootstrap_pvalue(net - eq, block=12, n_boot=1000)
    res["cross_cycle_vs_equal"] = cross_cycle_criteria(net, eq)
    res["market_stats"] = {m: summarize(rets[m].dropna(), rf) for m in MARKETS}

    # 敏感性：ES 倾斜比例 0% / 10% / 20% / 30% × 目标波动 0.08~0.20
    sens = {}
    for alpha in [0.0, 0.1, 0.2, 0.3]:
        b = ((1 - alpha) * trend_score + alpha * es_z).fillna(0.0)
        t = (1.0 + 0.25 * b.clip(-1, 1)).clip(0.6, 1.3)
        rw = t.div(t.sum(axis=1), axis=0).clip(upper=0.40)
        rw = rw.div(rw.sum(axis=1), axis=0)
        for tv in [0.08, 0.10, 0.12, 0.15, 0.20]:
            pp = (rw.shift(1) * rets).sum(axis=1)
            vv = pp.rolling(12, min_periods=6).std(ddof=1) * np.sqrt(12)
            kv = np.minimum(1.0, tv / vv.replace(0, np.nan)).fillna(1.0).clip(0.2, 1.0)
            ww = rw.mul((kv * gate).shift(1).fillna(1.0), axis=0).shift(1).fillna(0.0)
            nn, cc = net_return((ww * rets).sum(axis=1), ww, cost_bps=COST_BPS, rf=rf)
            sens[f"es{int(alpha*100)}_tv{int(tv*100)}"] = float(nn.mean() - eq.mean())
    res["sensitivity"] = {"grid": sens, **sensitivity_summary(sens)}

    pd.DataFrame({"v2": net, "equal": eq, **rets}).to_csv(OUT / "exp05_four_markets_net.csv")
    w.to_csv(OUT / "exp05_four_markets_weights.csv")
    (OUT / "exp05_p5_four_markets.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    print("=== P5 四市场 ES 预测力（未来 6M） ===")
    for m in MARKETS:
        r6 = res["es_predictivity"][m]["6M"]
        p = res["es_predictivity"][m]["perm_6M"]["p_two_sided"]
        print(f"  {m} [{COVERAGE_GRADE[m]:12s}] n={r6['n']:3d} IC={r6['spearman_ic']:+.3f} "
              f"Top-Bot={r6['top30_bot30']*100:+.2f}% t={r6['t']:+.2f} perm_p={p:.3f}")
    print("\n=== P5 四市场组合（扣 10bp 成本） ===")
    for k, v in res["portfolio"].items():
        if isinstance(v, dict):
            print(f"  {k:20s} ann={v['ann_ret']*100:+6.2f}% sharpe={v['sharpe']:+.2f} dd={v['max_dd']*100:+6.1f}%")
        else:
            print(f"  {k:20s}: {v:.4f}")
    print("  bootstrap:", res["bootstrap_vs_equal"])
    print("  敏感性:", {k: res["sensitivity"][k] for k in ["n_configs", "positive_share", "pass_70pct"]})


if __name__ == "__main__":
    main()
