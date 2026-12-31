"""生成自包含 HTML 实证报告（图表内嵌 base64，离线可看）。"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.ken_french import load_investment_sorts
from src.data.fred import load_all, pit_monthly
from src.data.prices import load_monthly
from src.features.expansion import es_v2
from src.backtest.metrics import cum_wealth, summarize

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = RES / "figs"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"


def save_png(fig, name: str) -> str:
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(p.read_bytes()).decode("ascii")


def fig1_investment() -> str:
    inv = load_investment_sorts().loc["2015-11-01":"2026-10-31"]
    w_lo = cum_wealth(inv["Lo 30"])
    w_hi = cum_wealth(inv["Hi 30"])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(w_lo.index, w_lo.values, label="低投资 Lo30（低资产扩张）", lw=2, color="#1f77b4")
    ax.plot(w_hi.index, w_hi.values, label="高投资 Hi30（高资产扩张）", lw=2, color="#d62728")
    ax.set_title("图1  扩张≠回报：2015-11~2026-10 低投资 vs 高投资净值（Ken French 真实数据）", fontsize=11)
    ax.set_ylabel("净值（起点=1）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    return save_png(fig, "fig1_investment")


def fig2_es_predictive() -> str:
    d = json.loads((RES / "exp02_macro_regime.json").read_text())
    h6 = d["horizon_6M"]
    labels = [x["label"] for x in h6]
    vals = [x["spread_mean"] * 100 for x in h6]
    ts = [x["spread_t"] for x in h6]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    colors = ["#2ca02c" if t > 2 else ("#d62728" if t < -2 else "#7f7f7f") for t in ts]
    bars = ax.barh(labels, vals, color=colors, alpha=0.9)
    for b, v, t in zip(bars, vals, ts):
        ax.text(v + (0.15 if v >= 0 else -0.15), b.get_y() + b.get_height() / 2,
                f"{v:+.2f}% (t={t:+.2f})", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(min(vals) - 2.2, max(vals) + 2.5)
    ax.set_title("图2  6个月 Top30−Bot30 收益差：ES_v2 / PCA 显著优于 v1 复刻，单指标反向", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    return save_png(fig, "fig2_es_predictive")


def fig3_timing_failure() -> str:
    d = json.loads((RES / "exp02_macro_regime.json").read_text())
    thr = d["threshold_sensitivity_ESv2"]
    bh = d["buy_and_hold_SPY"]
    keys = ["买入持有"] + list(thr.keys())
    ann = [bh["ann_ret"] * 100] + [thr[k]["ann_ret"] * 100 for k in thr]
    dd = [bh["max_dd"] * 100] + [thr[k]["max_dd"] * 100 for k in thr]
    expo = [100] + [thr[k]["exposure"] * 100 for k in thr]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.bar(x - 0.2, ann, width=0.4, label="年化收益 %", color="#1f77b4")
    ax.bar(x + 0.2, dd, width=0.4, label="最大回撤 %", color="#d62728", alpha=0.75)
    for i, (a, e) in enumerate(zip(ann, expo)):
        ax.text(i - 0.2, a + (0.4 if a >= 0 else -0.8), f"{a:+.1f}%", ha="center", fontsize=8)
        ax.text(i + 0.2, dd[i] - 1.4, f"持仓{e:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("图3  致命反证：把扩张度当仓位开关，年化从 +10.6% 跌至 -1.1%（空仓计现金收益）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    return save_png(fig, "fig3_timing_failure")


def fig4_regime_and_sec() -> str:
    d = json.loads((RES / "exp02_macro_regime.json").read_text())
    sec = json.loads((RES / "exp03_sec_fundamentals.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
    reg = d["regime_4q_SPY_6M"]
    names = list(reg.keys())
    means = [reg[k]["mean_6m"] * 100 for k in names]
    bars = ax1.bar(names, means, color=["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"][:len(names)])
    for b, v in zip(bars, means):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:+.2f}%", ha="center", fontsize=9)
    ax1.set_title("图4a  四象限下 SPY 未来6M均值\n衰退期并不差(+6.83%)，「衰退空仓」是错的", fontsize=10)
    ax1.set_ylabel("未来6M收益 %")
    ax1.grid(axis="y", alpha=0.25)

    labels = ["A 纯Capex增速>0\n(v1口径)", "B 营收增+毛利率升\n(v2口径)", "C 盈利扩张+Capex纪律", "D Capex增但毛利率降"]
    keys = ["A_纯Capex增速>0(SPECv1)", "B_营收增+毛利率升", "C_盈利扩张+Capex纪律", "D_Capex增但毛利率降"]
    spreads = [sec[k]["spread"] * 100 for k in keys]
    ts = [sec[k]["t"] for k in keys]
    colors = ["#d62728" if t < -1.5 else ("#2ca02c" if t > 1.5 else "#7f7f7f") for t in ts]
    bars2 = ax2.barh(labels, spreads, color=colors)
    for b, v, t in zip(bars2, spreads, ts):
        tx = 0.4 if v < 0 else v + 0.4
        ax2.text(tx, b.get_y() + b.get_height() / 2,
                 f"{v:+.2f}% (t={t:+.2f})", va="center", ha="left", fontsize=8)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlim(-10, 21)
    ax2.set_title("图4b  SEC EDGAR 严格PIT基本面：\n盈利扩张 +14.47%(t=1.99) vs Capex扩张 -7.18%(t=-2.39)", fontsize=10)
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return save_png(fig, "fig4_regime_sec")


def main() -> None:
    imgs = [fig1_investment(), fig2_es_predictive(), fig3_timing_failure(), fig4_regime_and_sec()]
    html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>穿越周期模型 v2 · 实证校验报告</title>
<style>
body{font-family:-apple-system,"Noto Sans CJK SC",sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1f2937;line-height:1.65}
h1{font-size:24px;border-bottom:3px solid #1f77b4;padding-bottom:10px}
h2{font-size:17px;color:#1f77b4;margin-top:28px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}
th,td{border:1px solid #d1d5db;padding:7px 10px;text-align:left}
th{background:#eff6ff}
.pos{color:#b91c1c;font-weight:600}.neg{color:#15803d;font-weight:600}
img{width:100%;border:1px solid #e5e7eb;border-radius:6px;margin:10px 0}
.box{background:#f8fafc;border-left:4px solid #1f77b4;padding:12px 16px;margin:14px 0}
.warn{background:#fef2f2;border-left:4px solid #dc2626;padding:12px 16px;margin:14px 0}
small{color:#6b7280}
</style></head><body>
<h1>穿越周期的长期投资回报模型 · v2 实证校验报告</h1>
<small>2026-12-31 · 数据：FRED / SEC EDGAR XBRL / Ken French Data Library / Yahoo Finance · 全部公开免费、严格 PIT 对齐</small>

<div class="warn"><b>核心结论（对 SPEC v1 的三重证伪）</b><br>
1. <b>「Capex 增速 &gt; 0 = 扩张可重仓」被证伪</b>：SEC 严格 PIT 下次年收益差 <b>-7.18%（t=-2.39）</b>；低投资组 11 年回撤比高投资组小 12.8pp。<br>
2. <b>「扩张度 ≥ 0.7 才持仓」被证伪</b>：q70 择时年化 <b>-1.08%</b>，而买入持有 SPY 为 <b>+10.63%</b>。<br>
3. <b>「周期下行空仓」被证伪</b>：衰退期 SPY 未来 6M 平均 <b>+6.83%</b>（胜率 80.7%），且 ES 在衰退期方向反向（t=-3.09）。
</div>

<div class="box"><b>v2 的修正方向</b>：把「扩张」重定义为<b>盈利扩张</b>（营收加速 + 毛利率上升 + 产能利用率↑ + 资本纪律），ES/PES 只用于<b>持仓内部结构倾斜</b>，禁止用作仓位开关；仓位控制交给<b>波动率目标 + 信用/趋势双闸门</b>；用 Stock-Watson PCA 替代主观等权，用滚动分位替代绝对 0.7，用 SEC <code>filed</code> 替代 100% 估计的发布日。</div>

<h2>1. 投资扩张反证（Ken French 投资排序组合）</h2>
<table><tr><th>区间</th><th>低投资 Lo30 年化</th><th>高投资 Hi30 年化</th><th>Lo−Hi</th><th>t</th><th>Lo30 回撤</th><th>Hi30 回撤</th></tr>
<tr><td>1963-07~2026-10</td><td>13.14%</td><td>10.01%</td><td class="pos">+1.95%</td><td>+2.03</td><td>-50.0%</td><td>-62.2%</td></tr>
<tr><td>SPEC 区间 2015-11~2026-10</td><td>15.87%</td><td>14.88%</td><td>-0.37%</td><td>+0.09</td><td class="pos">-20.1%</td><td>-32.9%</td></tr></table>
__IMG0__

<h2>2. 扩张度预测力：v2 显著优于 v1，但只做结构排序</h2>
<table><tr><th>信号</th><th>6M Top30−Bot30</th><th>t</th><th>12M Top30−Bot30</th><th>t</th></tr>
<tr><td>ES_v1 复刻（水平 z-score）</td><td>+2.21%</td><td>+2.64</td><td>+3.15%</td><td>+2.75</td></tr>
<tr><td><b>ES_v2（变化率+非线性惩罚）</b></td><td class="pos">+4.68%</td><td><b>+3.99</b></td><td class="pos">+7.88%</td><td><b>+5.29</b></td></tr>
<tr><td><b>PCA 扩散指数</b></td><td class="pos">+5.16%</td><td><b>+4.25</b></td><td class="pos">+8.17%</td><td><b>+4.99</b></td></tr>
<tr><td>T10Y2Y 水平 / Baa 利差水平</td><td class="neg">-2.72% / -4.26%</td><td>-2.08 / -2.81</td><td class="neg">-7.45% / -7.35%</td><td>-3.90 / -3.25</td></tr></table>
__IMG1__

<h2>3. 择时开关失败与 regime 交互</h2>
__IMG2__
<p>ES_v2 的预测力几乎全部集中在<b>过热</b> regime（6M Top−Bot +17.34%，t=7.15），而在<b>衰退</b> regime 方向反向（-4.93%，t=-3.09）。因此 v2 明确禁止「衰退用 ES 减仓」。</p>

<h2>4. 四象限与 SEC 严格 PIT 基本面检验</h2>
__IMG3__
<p>SEC XBRL 每条记录带真实报送日 <code>filed</code>，可构造零前视基本面面板；A 股/本地 MatrixOne 的 <code>publish_date_estimated=1</code> 问题有了可落地的替代路径。</p>

<h2>5. 交付物与下一步</h2>
<ul>
<li><code>SPEC_v2.md</code>：证据校准后的完整规格书（含红线、回测协议、组合构建）</li>
<li><code>CRITIQUE_v1.md</code>：6 个攻击点 + 10 问逐条裁决与证据强度分级</li>
<li><code>RESOURCES.md</code>：已实测的公开数据源清单、字段映射与发布滞后契约</li>
<li><code>src/</code> + <code>scripts/</code>：数据适配器、ES v2/PCA、SEC PIT 基本面、3 组可复现实证</li>
</ul>
<p><b>下一步（需在原 Windows 环境）</b>：接入 <code>src/data/local_matrixone.py</code> 读取本地 DV/OV10/JIA 与四市场行情，在预注册协议下完成 P3–P5 全量回测与 block bootstrap 检验。</p>
<small>所有结论基于公开数据实测；样本局限：个股 SEC 样本为 33 只大盘股、年度频率、含幸存者偏差，未扣交易成本。</small>
</body></html>"""
    for i, b64 in enumerate(imgs):
        html = html.replace(f"__IMG{i}__", f'<img src="data:image/png;base64,{b64}"/>')
    out = RES / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"报告生成: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
