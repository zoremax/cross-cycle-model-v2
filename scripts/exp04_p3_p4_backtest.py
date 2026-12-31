"""P3 + P4 全量组合回测：三尺度一致性、风控层、成本、bootstrap、敏感性、FF5 归因。

预注册设定（SPEC_v2 §6）：
  - 月度调仓，t 月末计算信号、t+1 月执行；
  - 单边成本 10bp；现金计 DFF/12；
  - 开发集 2015-11~2020-12，验证集 2021-01~2026-10（参数在验证集打开前固定）；
  - H1–H5 与穿越周期四条件如实报告，不挑选最优参数。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.ken_french import load_industry_49, load_ff5
from src.data.fred import load_all as load_fred, pit_monthly as fred_pit
from src.data.prices import load_monthly
from src.data.sec_industry import build_company_panel, CACHE as SEC_CACHE
from src.features.expansion import es_v2, rolling_z, mom
from src.backtest.portfolio import build_weights, orthogonalize_residual
from src.backtest.engine import (
    net_return, cross_cycle_criteria, block_bootstrap_pvalue,
    ff5_attribution, sensitivity_summary, capture_ratios,
)
from src.backtest.metrics import summarize, turnover, tstat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
COST_BPS = 10.0


def build_pes_cci(months: pd.DatetimeIndex, ind10: pd.DataFrame,
                  ind49: pd.DataFrame, pit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """用 SEC 严格 PIT 基本面构造行业级 PES / CCI（不可得时明确回退）。"""
    meta = {"n_sec_companies": len(list(SEC_CACHE.glob("*.json"))), "pes_source": "SEC_PIT"}
    empty = pd.DataFrame(index=months, columns=ind10.columns)
    if meta["n_sec_companies"] < 25:
        meta["pes_source"] = "residual_proxy_fallback"
        return empty.copy(), empty.copy(), empty.copy(), meta

    # 每年 1 月 1 日 + 每月末中的季度点，减少重复计算；这里按月精确 PIT
    asofs = [str(d.date()) for d in months]
    cpanel = build_company_panel(asofs)
    cpanel = cpanel[cpanel["rev_yoy"].notna() | cpanel["gm_chg"].notna()]
    # 分行业聚合（稳健中位数），截尾
    for col in ["rev_yoy", "gm_chg", "capex_disc", "gross_margin", "op_margin"]:
        if col in cpanel.columns:
            cpanel[col] = cpanel.groupby("asof")[col].transform(
                lambda s: s.clip(s.quantile(0.02), s.quantile(0.98))
            )
    # 仅保留「年报新发布」的观测（同一 rev_end 只取首次可用月），避免月度重复值污染同比
    fresh = cpanel[cpanel["rev_yoy"].notna() & (cpanel["rev_yoy"].abs() > 1e-9)].copy()
    fresh = fresh.drop_duplicates(subset=["ticker", "rev_end"], keep="first")
    g = fresh.groupby(["asof", "industry"]).agg(
        n=("ticker", "size"),
        rev_yoy=("rev_yoy", "median"),
        gm_chg=("gm_chg", "median"),
        capex_disc=("capex_disc", "median"),
        op_margin=("op_margin", "median"),
    ).reset_index()
    g["asof"] = pd.to_datetime(g["asof"])
    g = g.set_index(["asof", "industry"]).unstack("industry")
    # 年度 PIT 快照：只用每年 1–3 月已 filed 的最新观测（10-K 集中报送期），严格无前视
    g_q1 = g[g.index.month <= 3]
    g_ann = g_q1.groupby(g_q1.index.year).last()
    ann_idx = pd.to_datetime([f"{y}-03-31" for y in g_ann.index])

    def align(df: pd.DataFrame) -> pd.DataFrame:
        tmp = df.copy()
        tmp.index = ann_idx
        return tmp.reindex(index=months, method="ffill").reindex(columns=ind10.columns)

    # 年度截面标准化（只用当年截面，无前视），再 ffill 到月度
    z_cross = lambda d: d.sub(d.mean(axis=1), axis=0).div(
        d.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
    rev_accel_z = align(z_cross(g_ann["rev_yoy"].diff()))  # 营收 YoY 的年度变化 = 加速度
    gm_mom_z = align(z_cross(g_ann["gm_chg"]))             # 毛利率年度变化
    capex_disc_z = align(z_cross(g_ann["capex_disc"]))     # Capex/营收 - 自身3Y中位数

    # 宏观产能确认：CUMFNS 3M 变化（全行业共享，广播为同列 DataFrame）
    cum = rolling_z(mom(pit["CUMFNS"], 3), 60, 24)
    cum_df = pd.DataFrame({c: cum for c in ind10.columns}, index=months)
    # 行业内个股/子行业收益离散度（49 行业横截面 std 的月度值）
    disp_z = rolling_z(pd.Series(ind49.std(axis=1), index=ind49.index).reindex(months), 60, 24)
    disp_df = pd.DataFrame({c: disp_z for c in ind10.columns}, index=months)

    pes = (0.35 * rev_accel_z + 0.30 * gm_mom_z + 0.20 * cum_df
           - 0.15 * capex_disc_z).where(rev_accel_z.notna() | gm_mom_z.notna())

    # 12M 动量历史胜率（趋势信号质量，滚动无前视）
    mom12 = (1 + ind10).rolling(12).apply(np.prod, raw=True) - 1
    trend_win = (mom12 > 0).rolling(24, min_periods=12).mean()
    trend_z = (trend_win - trend_win.rolling(60, min_periods=24).mean()) / trend_win.rolling(60, min_periods=24).std(ddof=1)
    cci = (0.25 * (-rev_accel_z) + 0.20 * (-gm_mom_z) + 0.15 * capex_disc_z
           + 0.15 * disp_df + 0.10 * (-trend_z))
    meta["pes_coverage"] = float(pes.notna().any(axis=1).mean())
    meta["pes_first_date"] = str(pes.dropna(how="all").index.min().date()) if pes.notna().any().any() else None
    meta["n_companies_by_industry"] = cpanel.groupby("industry")["ticker"].nunique().to_dict()
    return pes, cci, capex_disc_z, meta


def run_variant(ind10: pd.DataFrame, bench: pd.Series, pes: pd.DataFrame, cci: pd.DataFrame,
                credit: pd.Series, rf: pd.Series,
                vol_target: float = 0.12, top_quantile: float = 0.5,
                gate_thr: float = 1.5, use_cons: bool = True, use_gate: bool = True,
                use_vol: bool = True, cost_bps: float = COST_BPS) -> dict:
    out = build_weights(ind10, bench, pes, cci, credit,
                        target_vol=vol_target, use_consistency=use_cons,
                        use_gate=use_gate, use_vol_target=use_vol,
                        min_names=8, top_quantile=top_quantile, gate_thr=gate_thr)
    w = out["weights"].reindex(ind10.index).fillna(0.0)
    gross = (w * ind10).sum(axis=1)
    net, cost = net_return(gross, w, cost_bps=cost_bps, rf=rf)
    ex = net - rf
    stats = summarize(net, rf)
    stats["turnover_mean"] = float(turnover(w).mean())
    stats["cost_drag_ann"] = float(cost.mean() * 12)
    stats["k_total_mean"] = float(out["k_total"].mean())
    stats["k_gate_lt1_share"] = float((out["k_gate"] < 1).mean())
    return {"stats": stats, "net": net, "gross": gross, "weights": w,
            "k_total": out["k_total"], "k_gate": out["k_gate"], "k_vol": out["k_vol"],
            "k_cons": out["k_cons"], "s_S": out["s_S"], "s_M": out["s_M"], "s_T": out["s_T"]}


def main() -> None:
    raw_fred = load_fred()
    pit = fred_pit(raw_fred)
    ind10_raw = load_industry_49(10)
    ind49_raw = load_industry_49(49)
    ff5 = load_ff5()
    spy = load_monthly("SPY")
    rf = raw_fred["DFF"].resample("ME").last().fillna(0.0) / 1200.0

    # 对齐到共同月度索引
    idx = pit.index.intersection(ind10_raw.index).intersection(ff5.index)
    idx = idx[idx >= "1993-01-31"]
    pit, ind10, ind49, ff5 = pit.loc[idx], ind10_raw.loc[idx], ind49_raw.loc[idx], ff5.loc[idx]
    bench = ff5["Mkt-RF"] + ff5["RF"]
    credit = pit["BAA10Y"].ffill()
    spy = spy.reindex(idx)

    pes, cci, capex_disc, meta = build_pes_cci(idx, ind10, ind49, pit)
    print("PES/CCI:", meta, flush=True)

    # 预注册参数（在打开验证集前固定）
    cfg = dict(vol_target=0.12, top_quantile=0.5, gate_thr=1.5,
               use_cons=True, use_gate=True, use_vol=True)
    eq10 = ind10.mean(axis=1)
    variants = {
        "S0_10行业等权": {"net": eq10, "weights": pd.DataFrame(1 / 10, index=idx, columns=ind10.columns),
                     "turnover": pd.Series(0.0, index=idx)},
        "S1_三尺度倾斜": run_variant(ind10, bench, pes, cci, credit, rf,
                                use_cons=False, use_gate=False, use_vol=False),
        "S2_加波动率目标": run_variant(ind10, bench, pes, cci, credit, rf,
                                 use_cons=False, use_gate=False, use_vol=True),
        "S3_加双闸门": run_variant(ind10, bench, pes, cci, credit, rf,
                              use_cons=False, use_gate=True, use_vol=True),
        "S4_完整v2(含一致性降仓)": run_variant(ind10, bench, pes, cci, credit, rf,
                                       use_cons=True, use_gate=True, use_vol=True),
    }
    s4 = variants["S4_完整v2(含一致性降仓)"]
    res = {
        "sample": [str(idx.min().date()), str(idx.max().date())], "n_months": len(idx),
        "pes_meta": meta, "config": cfg,
        "benchmarks": {
            "SPY_buy_hold": summarize(spy, rf),
            "10行业等权": summarize(eq10, rf),
        },
        "variants": {},
        "split": {},
    }
    for name, v in variants.items():
        r = v["net"] if isinstance(v, dict) else v
        ex = r - rf
        st = summarize(r, rf)
        if isinstance(v, dict) and "stats" in v:
            st.update({k: v["stats"][k] for k in ["turnover_mean", "cost_drag_ann",
                                                  "k_total_mean", "k_gate_lt1_share"]})
        else:
            st.update({"turnover_mean": 0.0, "cost_drag_ann": 0.0})
        st["excess_vs_eq10_t"] = tstat(ex - eq10)
        res["variants"][name] = st

    # 预注册开发/验证分割
    for label, sl in [("dev_2015_11_2020_12", slice("2015-11-01", "2020-12-31")),
                      ("val_2021_01_2026_10", slice("2021-01-01", None))]:
        d = {}
        for name, v in variants.items():
            r = v["net"] if isinstance(v, dict) else v
            d[name] = summarize(r.loc[sl], rf.loc[sl])
        d["SPY"] = summarize(spy.loc[sl], rf.loc[sl])
        res["split"][label] = d

    # 穿越周期四条件（完整 v2 / S3 风控版 vs SPY / 10行业等权）
    res["cross_cycle_S4_vs_SPY"] = cross_cycle_criteria(s4["net"], spy)
    res["cross_cycle_S4_vs_eq10"] = cross_cycle_criteria(s4["net"], eq10)
    s3 = variants["S3_加双闸门"]
    res["cross_cycle_S3_vs_eq10"] = cross_cycle_criteria(s3["net"], eq10)
    res["bootstrap_S3_excess_vs_eq10"] = block_bootstrap_pvalue(s3["net"] - eq10, block=12, n_boot=1000)

    # Block bootstrap 与 FF5 归因
    res["bootstrap_S4_excess_vs_eq10"] = block_bootstrap_pvalue(s4["net"] - eq10, block=12, n_boot=1000)
    res["bootstrap_S4_excess_vs_SPY"] = block_bootstrap_pvalue(s4["net"] - spy, block=12, n_boot=1000)
    res["ff5_attribution_S4"] = ff5_attribution(s4["net"] - rf, ff5)
    res["ff5_attribution_S1"] = ff5_attribution(variants["S1_三尺度倾斜"]["net"] - rf, ff5)

    # H2：行业级 PES vs 纯 Capex 强度对未来 6M 行业收益的区分度
    fwd6 = (1 + ind10).rolling(6).apply(np.prod, raw=True).shift(-6) - 1
    h2 = {}
    if meta["pes_source"] == "SEC_PIT" and pes.notna().any().any():
        for label, sig in [("PES_盈利扩张", pes), ("Capex强度_高投资(反向)", -capex_disc)]:
            df = pd.DataFrame({"sig": sig.stack(), "fwd": fwd6.stack()}).dropna().reset_index()
            df.columns = ["date", "industry", "sig", "fwd"]
            q70 = df.groupby("date")["sig"].transform("quantile", 0.7)
            q30 = df.groupby("date")["sig"].transform("quantile", 0.3)
            hi = df.loc[df["sig"] > q70, "fwd"]
            lo = df.loc[df["sig"] < q30, "fwd"]
            h2[label] = {
                "n": len(df), "spread": float(hi.mean() - lo.mean()),
                "t": tstat(hi - lo.mean()),
                "spearman_ic": float(df["sig"].corr(df["fwd"], method="spearman")),
            }
    res["H2_industry_PES"] = h2

    # 参数敏感性曲面（在完整样本与开发集上，报告正收益占比，不挑最优）
    sens_dev = {}
    idx_dev = idx[idx <= "2020-12-31"]
    ind_dev, pes_dev, cci_dev = ind10.loc[idx_dev], pes.loc[idx_dev], cci.loc[idx_dev]
    bench_dev, credit_dev, rf_dev = bench.loc[idx_dev], credit.loc[idx_dev], rf.loc[idx_dev]
    eq_dev = eq10.loc[idx_dev]
    for tv in [0.08, 0.10, 0.12, 0.15, 0.20]:
        for tq in [0.3, 0.4, 0.5, 0.6]:
            for gt in [1.0, 1.5, 2.0]:
                v = run_variant(ind_dev, bench_dev, pes_dev, cci_dev, credit_dev, rf_dev,
                                vol_target=tv, top_quantile=tq, gate_thr=gt)
                sens_dev[f"tv{tv}_tq{tq}_gt{gt}"] = float(v["stats"]["ann_ret"] - summarize(eq_dev, rf_dev)["ann_ret"])
    res["sensitivity_dev"] = {"grid": sens_dev, **sensitivity_summary(sens_dev)}

    # 保存净值与权重
    pd.DataFrame({k: (v["net"] if isinstance(v, dict) else v) for k, v in variants.items()}).to_csv(
        OUT / "exp04_net_returns.csv")
    s4["weights"].to_csv(OUT / "exp04_weights.csv")

    (OUT / "exp04_p3_p4.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    print("\n=== P3/P4 组合净值（全样本，扣 10bp 成本） ===")
    for k, v in res["variants"].items():
        print(f"  {k:26s} ann={v['ann_ret']*100:+6.2f}% vol={v['ann_vol']*100:5.1f}% "
              f"sharpe={v['sharpe']:+.2f} dd={v['max_dd']*100:+6.1f}% 换手={v['turnover_mean']:.2f}")
    print(f"  {'SPY 买入持有':26s} ann={res['benchmarks']['SPY_buy_hold']['ann_ret']*100:+6.2f}% "
          f"dd={res['benchmarks']['SPY_buy_hold']['max_dd']*100:+6.1f}%")
    print("\n=== 穿越周期四条件（S4 vs SPY） ===")
    cc = res["cross_cycle_S4_vs_SPY"]
    for k in ["rolling36_pos_ratio", "c1_pass", "strat_max_dd", "bench_max_dd",
              "worst_calendar_dd", "c2_pass", "up_capture", "down_capture",
              "c3_pass", "n_pos_12m", "n_pos_in_bad_bench", "c4_pass", "all_pass"]:
        print(f"  {k:24s}: {cc[k]}")
    print("\n=== Bootstrap / FF5 / 敏感性 ===")
    print("  bootstrap vs eq10:", res["bootstrap_S4_excess_vs_eq10"])
    print("  FF5:", res["ff5_attribution_S4"])
    print("  敏感性(dev):", {k: res["sensitivity_dev"][k] for k in ["n_configs", "positive_share", "pass_70pct"]})


if __name__ == "__main__":
    main()
