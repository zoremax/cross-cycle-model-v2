"""实证 02：宏观扩张度与未来收益 / 四象限 regime / 阈值敏感性。

回答 SPEC §9 的问题 1、4、7、9：
  Q1 「扩张市场 → 高回报」有历史证据吗？
  Q4 扩张度 >= 0.7 的阈值怎么定？
  Q7 与已有「regime 过滤器失败」是否冲突？
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.fred import load_all, pit_monthly
from src.data.prices import load_monthly
from src.features.expansion import es_v1_replica, es_v2, pca_diffusion, regime_4q
from src.backtest.metrics import summarize, tstat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def forward_ret(r: pd.Series, h: int) -> pd.Series:
    """未来 h 个月累计收益（在 t 月末信号下，t+1..t+h 的收益）。"""
    return (1 + r).rolling(h).apply(np.prod, raw=True).shift(-h) - 1


def evaluate_signal(sig: pd.Series, fwd: pd.Series, label: str) -> dict:
    df = pd.DataFrame({"sig": sig, "fwd": fwd}).dropna()
    if len(df) < 24:
        return {"label": label, "n": len(df)}
    ic = float(df["sig"].corr(df["fwd"], method="spearman"))
    q70 = df["sig"].rolling(60, min_periods=24).quantile(0.7)
    q30 = df["sig"].rolling(60, min_periods=24).quantile(0.3)
    hi = df.loc[df["sig"] > q70, "fwd"]
    lo = df.loc[df["sig"] < q30, "fwd"]
    spread = hi - lo.mean()
    return {
        "label": label, "n": len(df), "spearman_ic": ic,
        "top30_mean": float(hi.mean()), "bot30_mean": float(lo.mean()),
        "spread_mean": float(hi.mean() - lo.mean()), "spread_t": tstat(spread),
        "top_win": float((hi > 0).mean()), "bot_win": float((lo > 0).mean()),
    }


def main() -> None:
    raw = load_all()
    pit = pit_monthly(raw)
    spy = load_monthly("SPY")
    rf = raw["DFF"].resample("ME").last() / 1200.0
    idx = pit.index.intersection(spy.index)
    pit, spy, rf = pit.loc[idx], spy.loc[idx], rf.reindex(idx)

    v1 = es_v1_replica(pit)
    v2 = es_v2(pit)
    pca = pca_diffusion(pit, ["INDPRO", "MANEMP", "CUMFNS", "GDPC1", "CPIAUCSL",
                              "BAA10Y", "T10Y2Y", "ISRATIO", "HOUST", "PAYEMS"])
    reg = regime_4q(pit)

    res = {"sample": [str(idx.min().date()), str(idx.max().date())], "n_months": len(idx)}
    horizons = {"1M": 1, "3M": 3, "6M": 6, "12M": 12}
    for h_name, h in horizons.items():
        fwd = forward_ret(spy, h)
        res[f"horizon_{h_name}"] = [
            evaluate_signal(v1, fwd, "ES_v1_replica"),
            evaluate_signal(v2["es_v2"], fwd, "ES_v2"),
            evaluate_signal(pca, fwd, "PCA_diffusion"),
            evaluate_signal(pit["T10Y2Y"], fwd, "T10Y2Y_水平"),
            evaluate_signal(pit["BAA10Y"], fwd, "Baa企业债利差_水平"),
        ]

    # 四象限 regime 检验（对齐 SPEC §6.2 已有结论）
    fwd6 = forward_ret(spy, 6)
    reg_tbl = {}
    for name, grp in reg.groupby("regime"):
        f = fwd6.reindex(grp.index)
        reg_tbl[name] = {"n": int(f.notna().sum()), "mean_6m": float(f.mean()),
                         "median_6m": float(f.median()), "win_rate": float((f > 0).mean())}
    res["regime_4q_SPY_6M"] = reg_tbl

    # 阈值敏感性：v2 分数滚动分位阈值；空仓计现金收益 RF
    thr = {}
    for q in [0.5, 0.6, 0.7, 0.8, 0.9]:
        cut = v2["es_v2"].rolling(60, min_periods=24).quantile(q)
        buy = (v2["es_v2"] > cut).shift(1).fillna(False)
        r = (spy * buy + rf * (~buy)).fillna(0.0)
        s = summarize(r, rf)
        s["exposure"] = float(buy.mean())
        thr[f"q{int(q*100)}"] = s
    res["threshold_sensitivity_ESv2"] = thr
    res["buy_and_hold_SPY"] = summarize(spy, rf)
    # ES_v2 在每个 regime 内的 6M 区分度（检验是否只在特定状态下有效）
    res["ESv2_within_regime"] = {
        k: evaluate_signal(v2["es_v2"].reindex(grp.index), fwd6.reindex(grp.index), k)
        for k, grp in reg.groupby("regime")
    }

    # 2015-11 起（SPEC 区间）复核
    sub = slice("2015-11-01", None)
    res["SPEC区间"] = {
        "ES_v1_replica": evaluate_signal(v1.loc[sub], forward_ret(spy, 6).loc[sub], "ES_v1_replica_6M"),
        "ES_v2": evaluate_signal(v2["es_v2"].loc[sub], forward_ret(spy, 6).loc[sub], "ES_v2_6M"),
        "PCA": evaluate_signal(pca.loc[sub], forward_ret(spy, 6).loc[sub], "PCA_6M"),
    }

    (OUT / "exp02_macro_regime.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    # 打印精简摘要
    print("样本:", res["sample"], "月数:", res["n_months"])
    for hk, items in res.items():
        if not hk.startswith("horizon_"):
            continue
        print(f"\n--- {hk} ---")
        for it in items:
            print(f"  {it['label']:22s} IC={it.get('spearman_ic',0):+.3f} "
                  f"Top-Bot={it.get('spread_mean',0)*100:+.2f}% t={it.get('spread_t',0):+.2f}")
    print("\n--- 四象限 SPY 未来6M ---")
    for k, v in reg_tbl.items():
        print(f"  {k}: n={v['n']:3d} mean={v['mean_6m']*100:+.2f}% win={v['win_rate']:.2%}")
    print("\n--- 阈值敏感性（空仓计现金收益） ---")
    bh = res["buy_and_hold_SPY"]
    print(f"  买入持有SPY: ann={bh['ann_ret']*100:+.2f}% sharpe={bh['sharpe']:.2f} dd={bh['max_dd']*100:.1f}%")
    for k, v in thr.items():
        print(f"  {k}: ann={v['ann_ret']*100:+.2f}% sharpe={v['sharpe']:.2f} dd={v['max_dd']*100:.1f}% 持仓={v['exposure']:.1%}")
    print("\n--- 各 regime 内 ES_v2 区分度(6M) ---")
    for k, v in res["ESv2_within_regime"].items():
        print(f"  {k}: IC={v.get('spearman_ic',0):+.3f} Top-Bot={v.get('spread_mean',0)*100:+.2f}% t={v.get('spread_t',0):+.2f}")


if __name__ == "__main__":
    main()
