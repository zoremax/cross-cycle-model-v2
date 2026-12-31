"""P5 四市场国家层扩张度 ES（基于东财 PIT 宏观，严格 PUBLISH_DATE / 保守滞后）。

按 SPEC v2 红线 #6：每个市场仅使用其真实可得的 PIT 宏观指标，
覆盖不全的市场显式标记 coverage，且 ES 只用于结构倾斜、禁止做仓位开关。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.expansion import expanding_z, mom

# (指标名, 方向: +1 越高越好 / -1 越低越好, 所属分量)
MARKET_SPEC = {
    "US": [
        ("美国:供应管理协会(ISM):PMI:季调", +1, "growth"),
        ("美国:供应管理协会(ISM):服务业PMI:季调", +1, "growth"),
        ("美国:新增非农就业人数:当月值:季调", +1, "growth"),
        ("美国:耐用品:新增订单:季调:环比", +1, "growth"),
        ("美国:零售和食品服务销售额:初步估计:总计:季调:环比", +1, "growth"),
        ("美国:已开工的新建私人住宅:折年数:季调", +1, "growth"),
        ("美国:核心CPI:季调:当月同比", -1, "inflation"),
        ("美国:PPI:季调:环比", -1, "inflation"),
        ("美国:联邦基金利率目标:上限", -1, "rate"),
    ],
    "CN": [
        ("CN_PMI_制造业", +1, "growth"),
        ("CN_PMI_非制造业", +1, "growth"),
        ("CN_工业增加值_同比", +1, "growth"),
        ("CN_社零_同比", +1, "growth"),
        ("CN_固定资产投资_累计同比", +1, "growth"),
        ("CN_GDP_累计同比", +1, "growth"),
        ("CN_CPI_同比", -1, "inflation"),
        ("CN_PPI_同比", -1, "inflation"),
    ],
    "JP": [
        ("日本:景气动向指数:综合指数:先行指标", +1, "growth"),
        ("日本:失业率:季调", -1, "growth"),
        ("日本:核心CPI:当月同比", -1, "inflation"),
        ("日本利率决议", -1, "rate"),
    ],
    "HK": [
        ("中国香港:GDP:2021年价:当季同比", +1, "growth"),
        ("中国香港:商品贸易差额:当月同比", +1, "growth"),
        ("中国香港:楼宇买卖合约:成交金额:当月值", +1, "growth"),
        ("中国香港:失业率:季调", -1, "growth"),
        ("中国香港:CPI:综合类:当月同比", -1, "inflation"),
        ("中国香港:PPI:制造业:同比", -1, "inflation"),
    ],
}

COVERAGE_GRADE = {"US": "完整(9指标)", "CN": "完整(8指标)", "JP": "降维(4指标)", "HK": "降维(6指标)"}
ETF = {"US": "SPY", "CN": "FXI", "JP": "EWJ", "HK": "EWH"}


def country_es(panels: dict[str, pd.DataFrame], z_window: int = 36) -> dict[str, pd.DataFrame]:
    """用 3M 变化 + 扩展窗口 z-score 合成各国 ES，输出各分量与综合分。"""
    out = {}
    for mkt, spec in MARKET_SPEC.items():
        p = panels.get(mkt)
        if p is None:
            continue
        parts = {"growth": [], "inflation": [], "rate": []}
        for ind, sign, comp in spec:
            if ind not in p.columns:
                continue
            s = p[ind].interpolate(limit=2)
            z = expanding_z(mom(s, 3), min_periods=24) if z_window <= 0 else (
                (mom(s, 3) - mom(s, 3).rolling(z_window, min_periods=24).mean())
                / mom(s, 3).rolling(z_window, min_periods=24).std(ddof=1).replace(0, np.nan)
            )
            parts[comp].append(sign * z)
        g = pd.concat(parts["growth"], axis=1).mean(axis=1) if parts["growth"] else pd.Series(np.nan, index=p.index)
        inf = pd.concat(parts["inflation"], axis=1).mean(axis=1) if parts["inflation"] else pd.Series(np.nan, index=p.index)
        rate = (pd.concat(parts["rate"], axis=1).mean(axis=1).fillna(0.0)
                if parts["rate"] else pd.Series(0.0, index=p.index))
        # 通胀惩罚：仅在增长不强时惩罚（与 ES_v2 一致）
        penalty = -inf * (1.0 - np.clip(g, -1, 1)) / 2.0 - np.clip(inf - 1.5, 0, None)
        es = 0.55 * g + 0.15 * rate + 0.30 * penalty
        out[mkt] = pd.DataFrame({
            "es": es, "growth": g, "inflation": inf, "rate": rate,
        }, index=p.index)
    return out


def es_table(es_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({k: v["es"] for k, v in es_dict.items()})
