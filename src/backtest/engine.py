"""P4 完整回测引擎：成本、bootstrap、置换检验、敏感性、FF5 归因、穿越周期四条件。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.metrics import summarize, tstat, turnover, cum_wealth


def net_return(gross: pd.Series, w: pd.DataFrame, cost_bps: float = 10.0,
               rf: pd.Series | float = 0.0) -> tuple[pd.Series, pd.Series]:
    """扣交易成本并加入现金收益。turnover 为单边换手，成本 = 2*turnover*cost_bps。"""
    to = turnover(w).fillna(0.0)
    cost = 2.0 * to * (cost_bps / 10000.0)
    cash = (1.0 - w.sum(axis=1)).clip(lower=0.0)
    rf_s = pd.Series(rf, index=gross.index) if isinstance(rf, pd.Series) else pd.Series(rf, index=gross.index)
    net = gross - cost + cash * rf_s.fillna(0.0)
    return net.rename("net"), cost.rename("cost")


def rolling_36m_win_rate(ret: pd.Series) -> float:
    """SPEC §1.2 条件 1：滚动 36 个月正收益占比。"""
    r = ret.dropna()
    if len(r) < 36:
        return float((r > 0).mean())
    w = (1 + r).rolling(36).apply(np.prod, raw=True) - 1
    return float((w > 0).mean())


def capture_ratios(strat: pd.Series, bench: pd.Series) -> tuple[float, float]:
    """SPEC §1.2 条件 3：上行捕获率 / 下行捕获率。"""
    df = pd.concat([strat.rename("s"), bench.rename("b")], axis=1).dropna()
    up = df[df["b"] > 0]
    dn = df[df["b"] < 0]
    up_cap = float(up["s"].mean() / up["b"].mean()) if len(up) else np.nan
    dn_cap = float(dn["s"].mean() / dn["b"].mean()) if len(dn) else np.nan
    return up_cap, dn_cap


def nonoverlapping_12m(strat: pd.Series, bench: pd.Series) -> pd.DataFrame:
    """SPEC §1.2 条件 4：非重叠 12M 区间（每 12 个月切一段）。"""
    s = (1 + strat.fillna(0.0)).cumprod()
    b = (1 + bench.fillna(0.0)).cumprod()
    rows = []
    for i in range(0, len(s), 12):
        seg = s.iloc[i:i + 12]
        bseg = b.iloc[i:i + 12]
        if len(seg) < 12:
            break
        rows.append({
            "start": str(seg.index[0].date()), "end": str(seg.index[-1].date()),
            "strat_12m": float(seg.iloc[-1] / (s.iloc[i - 1] if i > 0 else 1.0) - 1),
            "bench_12m": float(bseg.iloc[-1] / (b.iloc[i - 1] if i > 0 else 1.0) - 1),
        })
    return pd.DataFrame(rows)


def cross_cycle_criteria(strat: pd.Series, bench: pd.Series,
                         dd_ratio_limit: float = 0.70, annual_dd_limit: float = 0.15) -> dict:
    """SPEC §1.2 穿越周期四项可证伪条件。"""
    s = summarize(strat)
    b = summarize(bench)
    up_cap, dn_cap = capture_ratios(strat, bench)
    w36 = rolling_36m_win_rate(strat)
    seg = nonoverlapping_12m(strat, bench)
    n_pos = int((seg["strat_12m"] > 0).sum())
    n_bad_bench = int((seg["bench_12m"] <= -0.10).sum())
    n_pos_in_bad = int(((seg["strat_12m"] > 0) & (seg["bench_12m"] <= -0.10)).sum())
    # 单自然年最大回撤
    annual_dd = {}
    for y, g in strat.groupby(strat.index.year):
        annual_dd[int(y)] = float(((1 + g).cumprod() / (1 + g).cumprod().cummax() - 1).min())
    worst_year_dd = min(annual_dd.values()) if annual_dd else 0.0
    c1 = w36 >= 0.60
    c2 = (s["max_dd"] <= b["max_dd"] * dd_ratio_limit) and (worst_year_dd >= -annual_dd_limit)
    c3 = (up_cap >= 0.70) and (dn_cap <= 0.60)
    c4 = (n_pos >= 3) and (n_pos_in_bad >= 1)
    return {
        "rolling36_pos_ratio": w36, "c1_pass": bool(c1),
        "strat_max_dd": s["max_dd"], "bench_max_dd": b["max_dd"], "worst_calendar_dd": worst_year_dd,
        "c2_pass": bool(c2), "up_capture": up_cap, "down_capture": dn_cap, "c3_pass": bool(c3),
        "n_12m": len(seg), "n_pos_12m": n_pos, "n_bad_bench_12m": n_bad_bench,
        "n_pos_in_bad_bench": n_pos_in_bad, "c4_pass": bool(c4),
        "all_pass": bool(c1 and c2 and c3 and c4), "segments": seg.to_dict("records"),
    }


def block_bootstrap_pvalue(excess: pd.Series, block: int = 12, n_boot: int = 1000,
                           seed: int = 42) -> dict:
    """移动块 bootstrap：检验策略超额收益均值是否显著 > 0（保留序列自相关）。"""
    x = excess.dropna().values
    n = len(x)
    if n < 24:
        return {"mean": float(x.mean()) if n else 0.0, "p_one_sided": 1.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    obs = float(x.mean())
    # 中心化块 bootstrap：H0 为真实均值=0；保留自相关，同时输出原始块分布 CI
    xc = x - obs
    means_raw = np.empty(n_boot)
    means_null = np.empty(n_boot)
    n_blocks = int(np.ceil(n / block))
    for i in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        means_raw[i] = x[idx].mean()
        means_null[i] = xc[idx].mean()
    p = float((means_null >= obs).mean())
    return {
        "mean": obs, "p_one_sided": p,
        "ci95": [float(np.quantile(means_raw, 0.025)), float(np.quantile(means_raw, 0.975))],
        "null_ci95": [float(np.quantile(means_null, 0.025)), float(np.quantile(means_null, 0.975))],
        "n_boot": n_boot, "block": block,
    }


def permutation_pvalue(signal: pd.Series, fwd: pd.Series, block: int = 6,
                       n_perm: int = 1000, seed: int = 42) -> dict:
    """信号错位（循环块平移）置换检验：保留信号与收益各自自相关，打破同期关系。"""
    df = pd.concat([signal.rename("sig"), fwd.rename("fwd")], axis=1).dropna()
    if len(df) < 24:
        return {"obs": 0.0, "p_two_sided": 1.0}
    sig = df["sig"].values
    fwd_v = df["fwd"].values
    n = len(sig)
    obs = float(np.corrcoef(sig, fwd_v)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        shift = int(rng.integers(block, n - block + 1))
        null[i] = np.corrcoef(np.roll(sig, shift), fwd_v)[0, 1]
    # 循环平移的零分布均值为 0，用双尾 |null| >= |obs|
    p = float((np.abs(null) >= abs(obs)).mean())
    return {"obs": obs, "p_two_sided": p, "n_perm": n_perm, "block": block}


def ff5_attribution(excess: pd.Series, factors: pd.DataFrame) -> dict:
    """FF5 回归：excess = α + b1*Mkt + b2*SMB + b3*HML + b4*RMW + b5*CMA + ε。"""
    cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"] if c in factors.columns]
    df = pd.concat([excess.rename("y"), factors[cols]], axis=1).dropna()
    if len(df) < 24:
        return {}
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols])
    y = df["y"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(df) - X.shape[1]
    s2 = float((resid ** 2).sum() / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    r2 = 1.0 - float((resid ** 2).sum() / ((y - y.mean()) ** 2).sum())
    out = {
        "n": len(df), "r2": r2, "alpha_monthly": float(beta[0]), "alpha_ann": float(beta[0] * 12),
        "alpha_t": float(beta[0] / se[0]),
        "betas": {c: float(b) for c, b in zip(cols, beta[1:])},
        "tstats": {c: float(b / s) for c, b, s in zip(cols, beta[1:], se[1:])},
    }
    return out


def sensitivity_summary(results: dict[str, float]) -> dict:
    """参数敏感性曲面：正收益占比 >= 70% 才接受（红线 #5）。"""
    vals = np.array(list(results.values()), dtype=float)
    pos = float((vals > 0).mean()) if len(vals) else 0.0
    return {
        "n_configs": len(vals), "positive_share": pos,
        "min": float(vals.min()) if len(vals) else np.nan,
        "median": float(np.median(vals)) if len(vals) else np.nan,
        "max": float(vals.max()) if len(vals) else np.nan,
        "pass_70pct": bool(pos >= 0.70),
    }
