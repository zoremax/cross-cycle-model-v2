"""P3 组合构建：三尺度一致性 + L0/L1 条件独立 + 波动率目标 + 双闸门 + 约束投影。

严格遵循 SPEC_v2 §2.3 / §3.1 / §4.5 / §7：
  - 所有信号在 t 月末计算，权重 shift(1) 到 t+1 月执行；
  - 全样本统计量禁止进入信号：标准化均用 expanding / rolling；
  - ES/PES 禁止作为仓位开关（红线 #7），只做持仓内部结构倾斜；
  - 仓位开关只由「波动率目标 + 信用/趋势双闸门 + 一致性分级降仓」决定。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _tanh_z(s: pd.Series, window: int = 60, min_periods: int = 24, scale: float = 1.5) -> pd.Series:
    """滚动 z-score 后 tanh 压到 [-1, 1]，无前视。"""
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return np.tanh(((s - mu) / sd.replace(0, np.nan)) / scale)


def momentum_score(ind_ret: pd.DataFrame, windows: tuple[int, ...] = (1, 3, 6)) -> pd.DataFrame:
    """多窗口价格动量，逐窗口滚动标准化至 [-1,1] 后等权合成。"""
    parts = []
    for w in windows:
        m = (1 + ind_ret).rolling(w).apply(np.prod, raw=True) - 1
        parts.append(m.apply(lambda s: _tanh_z(s, 60, 24), raw=False))
    return sum(parts) / len(parts)


def strategic_slope(ind_ret: pd.DataFrame, bench: pd.Series, window: int = 36) -> pd.DataFrame:
    """S 尺度：行业相对基准 36M 累计超额收益的 OLS 斜率（标准化至 [-1,1]）。"""
    excess = ind_ret.sub(bench, axis=0)
    cum = np.log1p(excess).cumsum()
    out = pd.DataFrame(index=ind_ret.index, columns=ind_ret.columns, dtype=float)
    x = np.arange(window, dtype=float)
    xc = x - x.mean()
    denom = float((xc ** 2).sum())
    for col in ind_ret.columns:
        c = cum[col]
        for i in range(window - 1, len(c)):
            y = c.iloc[i - window + 1:i + 1].values
            if not np.isfinite(y).all():
                continue
            out.iloc[i, out.columns.get_loc(col)] = float((xc * (y - y.mean())).sum() / denom)
    return out.apply(lambda s: _tanh_z(s, 60, 24), raw=False)


def orthogonalize_residual(ind_ret: pd.DataFrame, bench: pd.Series,
                           window: int = 60, min_periods: int = 36) -> pd.DataFrame:
    """L0/L1 条件独立：扩展窗口回归 r_i = α + β_i·r_bench + ε_i，输出残差 ε_i。"""
    out = pd.DataFrame(index=ind_ret.index, columns=ind_ret.columns, dtype=float)
    common = ind_ret.index.intersection(bench.index)
    b = bench.reindex(common)
    x = ind_ret.reindex(common)
    for col in x.columns:
        y = x[col]
        beta = pd.Series(index=common, dtype=float)
        for i in range(min_periods - 1, len(common)):
            bx = b.iloc[max(0, i - window + 1):i + 1].values
            by = y.iloc[max(0, i - window + 1):i + 1].values
            ok = np.isfinite(bx) & np.isfinite(by)
            if ok.sum() < min_periods or np.std(bx[ok]) == 0:
                continue
            beta.iloc[i] = float(np.cov(by[ok], bx[ok])[0, 1] / np.var(bx[ok], ddof=1))
        out.loc[common, col] = y - beta * b
    return out


def consistency_multiplier(s_scores: pd.DataFrame, m_scores: pd.DataFrame,
                           t_scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按 SPEC §2.3 计算一致性 C、分歧度 D 与分级降仓系数 k_cons（行业层面）。"""
    arr_s = s_scores.values
    arr_m = m_scores.values
    arr_t = t_scores.values
    c = (arr_s + arr_m + arr_t) / 3.0
    d = np.maximum.reduce([arr_s, arr_m, arr_t]) - np.minimum.reduce([arr_s, arr_m, arr_t])
    pos = (arr_s > 0).astype(int) + (arr_m > 0).astype(int) + (arr_t > 0).astype(int)
    k = np.full(c.shape, 0.4)
    k[(pos >= 2) & (d < 1.0)] = 0.70
    k[(pos == 3) & (d < 0.5)] = 1.00
    k = pd.DataFrame(k, index=s_scores.index, columns=s_scores.columns)
    return pd.DataFrame(c, index=s_scores.index, columns=s_scores.columns), k


def vol_target(weights: pd.DataFrame, ind_ret: pd.DataFrame,
               target: float = 0.12, window: int = 12, min_periods: int = 6) -> pd.Series:
    """波动率目标：k_vol = min(1, target / σ̂_past)，σ̂ 为组合月度已实现波动年化。"""
    port = (weights.shift(1) * ind_ret).sum(axis=1)
    vol = port.rolling(window, min_periods=min_periods).std(ddof=1) * np.sqrt(12)
    return np.minimum(1.0, target / vol.replace(0, np.nan)).fillna(1.0).clip(0.2, 1.0)


def dual_gate(credit: pd.Series, bench: pd.Series, ma_window: int = 12,
              z_window: int = 60, thr: float = 1.5) -> pd.Series:
    """信用利差 3M 上行 > thr σ 且 指数 < 12M 均线 -> 0.2；仅其一 -> 0.6；否则 1.0。"""
    dc = credit.diff(3)
    z = (dc - dc.rolling(z_window, min_periods=24).mean()) / dc.rolling(z_window, min_periods=24).std(ddof=1)
    credit_up = (z > thr).fillna(False)
    px = (1 + bench.fillna(0.0)).cumprod()
    ma = px.rolling(ma_window, min_periods=ma_window).mean()
    trend_down = (px < ma).fillna(False)
    k = pd.Series(1.0, index=bench.index)
    k[credit_up ^ trend_down] = 0.6
    k[credit_up & trend_down] = 0.2
    return k.rename("k_gate")


def project_weights(raw: pd.DataFrame, prev: pd.Series | None = None,
                    max_ind: float = 0.20, max_turnover: float = 1.0,
                    min_names: int = 8, normalize: bool = True) -> pd.DataFrame:
    """约束投影：单行业上限、换手上限、有效持仓数下限（现金补足）。"""
    out = raw.copy()
    n_cols = out.shape[1]
    cap = min(max_ind, 1.0)
    # 单行业上限 + 保留正权重
    out = out.clip(lower=0.0, upper=cap)
    # 有效持仓数约束：若正文案数不足 min_names（且可用列足够），把权重均匀化到 top min_names
    min_names = min(min_names, n_cols)
    if min_names > 1:
        row_n = (out > 1e-6).sum(axis=1)
        need = row_n < min_names
        if need.any():
            top = out.apply(lambda r: r.nlargest(min_names).index, axis=1)
            for dt in out.index[need]:
                cols = list(top.loc[dt])
                score = out.loc[dt, cols].fillna(0.0)
                if score.sum() <= 0:
                    score = pd.Series(1.0, index=cols)
                out.loc[dt, :] = 0.0
                out.loc[dt, cols] = (score / score.sum()).clip(upper=cap).values
    # 归一化到 1（风控层缩放后调用时必须 normalize=False，否则会抵消降仓）
    if normalize:
        s = out.sum(axis=1).replace(0, np.nan)
        out = out.div(s, axis=0).fillna(0.0).clip(upper=cap)
    else:
        out = out.fillna(0.0).clip(lower=0.0, upper=cap)
    # 换手约束：sum(|w_t - w_{t-1}|)/2 <= max_turnover
    if prev is not None:
        prev_aligned = prev.reindex(out.columns).fillna(0.0)
    else:
        prev_aligned = pd.Series(0.0, index=out.columns)
    for i, dt in enumerate(out.index):
        w = out.iloc[i].values
        delta = np.abs(w - prev_aligned.values).sum() / 2.0
        if delta > max_turnover:
            alpha = max_turnover / delta
            w = prev_aligned.values + alpha * (w - prev_aligned.values)
        out.iloc[i] = w
        prev_aligned = pd.Series(w, index=out.columns)
    return out


def build_weights(ind_ret: pd.DataFrame, bench: pd.Series, pes: pd.DataFrame,
                  cci: pd.DataFrame, credit: pd.Series,
                  target_vol: float = 0.12, use_consistency: bool = True,
                  use_gate: bool = True, use_vol_target: bool = True,
                  min_names: int = 8, top_quantile: float = 0.5,
                  gate_thr: float = 1.5) -> dict[str, pd.DataFrame | pd.Series]:
    """端到端构建月度目标权重（t 月末信号 -> t+1 月持仓，已 shift(1)）。"""
    idx = ind_ret.index
    s = strategic_slope(ind_ret, bench, 36)
    t = momentum_score(ind_ret)

    # M 尺度：行业盈利扩张 PES（若缺则用滚动标准化残差强度代理） + 宏观产能确认
    if pes is not None and pes.shape == ind_ret.shape and pes.notna().any().any():
        m = pes.apply(lambda col: _tanh_z(col, 60, 24), raw=False).fillna(0.0)
    else:
        resid = orthogonalize_residual(ind_ret, bench, 60, 36)
        m = (1 + resid).rolling(6).apply(np.prod, raw=True) - 1
        m = m.apply(lambda col: _tanh_z(col, 60, 24), raw=False)

    c, k_cons_ind = consistency_multiplier(s, m, t)
    # CCI 越高越回避；截面标准化到 [-1,1]
    cci_z = pd.DataFrame(0.0, index=idx, columns=ind_ret.columns)
    if cci is not None and cci.shape == ind_ret.shape and cci.notna().any().any():
        cci_z = cci.apply(lambda col: _tanh_z(col, 60, 24), raw=False).fillna(0.0)

    score = 0.30 * s + 0.40 * m + 0.30 * t - 0.25 * cci_z
    # 行业截面排名选 Top q
    cut = score.quantile(1 - top_quantile, axis=1)
    selected = score.gt(cut, axis=0)
    raw = score.where(selected & (score > 0), 0.0)
    raw = raw.div(raw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    # 一致性分级降仓（组合层面：按行业加权平均 k_cons）
    k_cons = (k_cons_ind * raw).sum(axis=1)
    k_cons = k_cons.where(raw.sum(axis=1) > 0, 0.4)
    k_cons = k_cons.fillna(0.4).clip(0.4, 1.0)

    w_base = project_weights(raw, min_names=min_names)
    k_v = vol_target(w_base, ind_ret, target_vol) if use_vol_target else pd.Series(1.0, index=idx)
    k_g = dual_gate(credit.reindex(idx).ffill(), bench.reindex(idx), 12, 60, gate_thr) if use_gate else pd.Series(1.0, index=idx)
    k_c = k_cons if use_consistency else pd.Series(1.0, index=idx)

    k_total = (k_v * k_g * k_c).fillna(1.0).clip(0.0, 1.0)
    final = w_base.mul(k_total, axis=0)
    final = project_weights(final, min_names=0, normalize=False)
    # t 月末信号 -> t+1 月执行，严格滞后一期，消除同月收益前视
    final = final.shift(1).fillna(0.0)
    k_total = k_total.shift(1).fillna(1.0)

    return {
        "weights": final, "k_total": k_total, "k_vol": k_v, "k_gate": k_g,
        "k_cons": k_c, "s_S": s, "s_M": m, "s_T": t, "C": c,
    }
