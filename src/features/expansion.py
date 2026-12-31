"""扩张度评分卡：v1 复刻 vs v2 修订。

v1 的问题（见 SPEC_v2.md）：
  - 用水平值 z-score，趋势项长期单调递增 z 值失真
  - CPI↑、利率↑ 硬编码负号，混淆「复苏期加息」与「滞胀期加息」
  - 主观等权，阈值 0.7 无校准
  - 全样本标准化会引入前视偏差

v2 的改法：
  - 所有输入先做「变化率/惊喜」而非水平
  - 通胀/利率以「偏离 12M 均值 + 与增长方向的交互」处理
  - 权重由扩展窗口 PCA/岭回归学习，等权仅作对照基准
  - 标准化用扩展窗口（expanding），阈值用滚动分位数
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_z(s: pd.Series, window: int = 60, min_periods: int = 24) -> pd.Series:
    """仅用过去窗口的均值/标准差，无前视。"""
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return (s - mu) / sd.replace(0, np.nan)


def expanding_z(s: pd.Series, min_periods: int = 24) -> pd.Series:
    mu = s.expanding(min_periods=min_periods).mean()
    sd = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - mu) / sd.replace(0, np.nan)


def mom(s: pd.Series, k: int = 3) -> pd.Series:
    """k 个月变化（月频适用）。"""
    return s.diff(k)


def es_v1_replica(pit: pd.DataFrame) -> pd.Series:
    """按 SPEC v1 §4.2 的方向近似复刻（PMI 在 FRED 已下架，用 INDPRO+MANEMP+CUMFNS 代理）。"""
    growth = rolling_z(pit["INDPRO"]) + rolling_z(pit["MANEMP"]) + rolling_z(pit["CUMFNS"])
    gdp = rolling_z(pit["GDPC1"])
    cpi = rolling_z(pit["CPIAUCSL"])
    fed = rolling_z(pit["DFF"])
    y10 = rolling_z(pit["GS10"])
    raw = 0.2 * growth + 0.2 * gdp - 0.2 * cpi - 0.2 * fed - 0.2 * y10
    return (raw - raw.rolling(60, min_periods=24).mean()) / raw.rolling(60, min_periods=24).std()


def es_v2(pit: pd.DataFrame, w: dict | None = None) -> pd.DataFrame:
    """v2 扩张度：增长惊喜 + 盈利/产能确认 + 金融条件（非线性通胀/利率）。"""
    w = w or {"growth": 0.35, "capacity": 0.20, "credit": 0.20, "inflation_penalty": 0.15, "rate_penalty": 0.10}

    # 1) 增长惊喜：3M 工业生产/就业/实际GDP 变化，滚动标准化
    g = pd.concat([
        expanding_z(mom(pit["INDPRO"], 3)),
        expanding_z(mom(pit["MANEMP"], 3)),
        expanding_z(mom(pit["GDPC1"], 1)),
    ], axis=1).mean(axis=1)

    # 2) 产能与库存确认：产能利用率上升 + 库销比下降 = 真实需求扩张
    cap = (expanding_z(mom(pit["CUMFNS"], 3)) - expanding_z(mom(pit["ISRATIO"], 3))) / 2.0

    # 3) 金融条件：信用利差收窄(好) + 期限利差陡峭(好) + 美元不过强
    # 注：BAMLH0A0HYM2 在 FRED 仅提供近 3 年，长样本改用 1990 起完整的 BAA10Y
    cred_spread = pit["BAA10Y"] if pit["BAA10Y"].notna().sum() > 100 else pit["BAMLH0A0HYM2"]
    credit = (
        -expanding_z(mom(cred_spread, 3))
        + expanding_z(mom(pit["T10Y2Y"], 3))
        - expanding_z(mom(pit["DTWEXBGS"], 3))
    ) / 3.0

    # 4) 通胀惩罚：只在「通胀加速且增长不强」时惩罚（滞胀），而非一律负号
    cpi_acc = expanding_z(mom(pit["CPILFESL"], 3))
    inf_penalty = -cpi_acc * (1.0 - np.clip(g, -1, 1)) / 2.0 - np.clip(cpi_acc - 1.5, 0, None)

    # 5) 利率惩罚：只在「利率上行 + 信用利差走阔」时惩罚（融资压力），而非一律负号
    rate_up = expanding_z(mom(pit["GS10"], 3))
    spread_up = expanding_z(mom(cred_spread, 3))
    rate_penalty = -np.clip(rate_up, 0, None) * np.clip(spread_up + 0.5, 0, None)

    score = (w["growth"] * g + w["capacity"] * cap + w["credit"] * credit
             + w["inflation_penalty"] * inf_penalty + w["rate_penalty"] * rate_penalty)
    return pd.DataFrame({
        "es_v2": score, "g": g, "cap": cap, "credit": credit,
        "inf_penalty": inf_penalty, "rate_penalty": rate_penalty,
    })


def pca_diffusion(pit: pd.DataFrame, cols: list[str], n_comp: int = 1,
                  window: int = 60, min_periods: int = 36) -> pd.Series:
    """Stock-Watson 扩散指数：滚动窗口 PCA 第一主成分，严格无前视。"""
    z = pd.DataFrame({c: expanding_z(pit[c]) for c in cols if c in pit.columns})
    z = z.dropna(how="all")
    out = pd.Series(index=z.index, dtype=float)
    for i in range(window, len(z)):
        block = z.iloc[i - window:i].fillna(0.0)
        if block.shape[1] < 2:
            continue
        cov = np.cov(block.values, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        v = evecs[:, -n_comp:]
        out.iloc[i] = float(z.iloc[i].fillna(0.0).values @ v[:, 0])
    return out.rename("pca_diffusion")


def regime_4q(pit: pd.DataFrame) -> pd.DataFrame:
    """增长动量 × 通胀动量四象限；动量用 3M 变化，避免把水平 50 当阈值。"""
    g = mom(pit["INDPRO"], 3)
    p = mom(pit["CPIAUCSL"], 3)
    g_med = g.rolling(60, min_periods=24).median()
    p_med = p.rolling(60, min_periods=24).median()
    up, inf = g > g_med, p > p_med
    reg = pd.Series(np.where(up & ~inf, "复苏", np.where(up & inf, "过热",
                    np.where(~up & inf, "滞胀", "衰退"))), index=pit.index)
    return pd.DataFrame({"regime": reg, "g_mom": g, "p_mom": p})
