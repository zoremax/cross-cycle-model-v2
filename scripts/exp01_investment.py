"""实证 01：直接检验「Capex/资产扩张 = 高回报」是否成立。

SPEC v1 §4.3 把「Capex 增速 > 0」列为扩张市场判据，并隐含「扩张 → 可重仓」。
Ken French 投资排序组合按总资产增长率排序（t-2 → t-1，滞后于股价，PIT 干净）。
若低投资组长期跑赢高投资组，则 SPEC 的「扩张=买」映射在截面层面系统性反向。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.data.ken_french import load_investment_sorts, load_ff_factors, load_industry_49
from src.backtest.metrics import summarize, tstat

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    inv = load_investment_sorts()
    ff5 = load_ff_factors()
    ind = load_industry_49()

    common = inv.index.intersection(ff5.index)
    inv = inv.loc[common]
    ff5 = ff5.loc[common]
    spread = inv["Lo 30"] - inv["Hi 30"]
    spread_q5 = inv["Lo 20"] - inv["Hi 20"]

    windows = {
        "全样本 1963-07~2026-10": ("1963-07-01", "2026-10-31"),
        "SPEC区间 2015-11~2026-10": ("2015-11-01", "2026-10-31"),
        "近10年 2016-11~2026-10": ("2016-11-01", "2026-10-31"),
        "疫情后 2021-01~2026-10": ("2021-01-01", "2026-10-31"),
        "2015-2020": ("2015-11-01", "2020-12-31"),
    }
    report = {}
    for name, (a, b) in windows.items():
        sl = slice(a, b)
        s_lo, s_hi = inv.loc[sl, "Lo 30"], inv.loc[sl, "Hi 30"]
        sp = spread.loc[sl]
        cma = ff5.loc[sl, "CMA"] if "CMA" in ff5.columns else pd.Series(dtype=float)
        report[name] = {
            "Lo30": summarize(s_lo, ff5.loc[sl, "RF"]),
            "Hi30": summarize(s_hi, ff5.loc[sl, "RF"]),
            "Lo_minus_Hi": summarize(sp),
            "Lo_minus_Hi_ann_t": tstat(sp),
            "CMA_ann_mean": float(cma.mean() * 12) if len(cma) else None,
            "CMA_t": tstat(cma) if len(cma) else None,
            "quintile_Lo20_minus_Hi20_ann": summarize(inv.loc[sl, "Lo 20"] - inv.loc[sl, "Hi 20"])["ann_ret"],
        }

    # 行业轮动 vs 买入持有：49 行业月度收益的横截面离散度与自动轮动难度
    ind_sub = ind.loc["2015-11-01":"2026-10-31"]
    cross_std = ind_sub.std(axis=1)
    winner = ind_sub.idxmax(axis=1)
    loser = ind_sub.idxmin(axis=1)
    # 上月冠军在下一个月的表现（反转/动量检验）
    f1 = ind_sub.shift(-1)
    champ_next = pd.Series([f1.loc[d, w] for d, w in winner.items() if d in f1.index])
    all_next = f1.stack()
    report["行业轮动诊断"] = {
        "月均横截面标准差": float(cross_std.mean()),
        "上月冠军次月平均收益": float(champ_next.mean()),
        "全体行业次月平均收益": float(all_next.mean()),
        "冠军次月胜率": float((champ_next > 0).mean()),
        "冠军vs全体差值t": tstat(champ_next - float(all_next.mean())),
    }

    (OUT / "exp01_investment.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
