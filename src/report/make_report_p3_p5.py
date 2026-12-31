"""生成 P3–P5 全量组合回测可视化报告（自包含 HTML，图表内嵌 base64）。"""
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

from src.backtest.metrics import cum_wealth, max_drawdown

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = RES / "figs"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
RED, GREEN, BLUE, ORANGE = "#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"

D4 = json.loads((RES / "exp04_p3_p4.json").read_text())
D5 = json.loads((RES / "exp05_p5_four_markets.json").read_text())
RET4 = pd.read_csv(RES / "exp04_net_returns.csv", index_col=0, parse_dates=True)
RET5 = pd.read_csv(RES / "exp05_four_markets_net.csv", index_col=0, parse_dates=True)
from src.data.prices import load_monthly
SPY = load_monthly("SPY").reindex(RET4.index).fillna(0.0)


def save_png(fig, name: str) -> str:
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(p.read_bytes()).decode("ascii")


def fig5_wealth() -> str:
    cols = ["S0_10行业等权", "S1_三尺度倾斜", "S2_加波动率目标", "S3_加双闸门", "S4_完整v2(含一致性降仓)", "SPY"]
    labels = ["10行业等权", "S1 三尺度倾斜", "S2 +波动率目标", "S3 +双闸门", "S4 完整v2", "SPY 买入持有"]
    colors = ["#7f7f7f", BLUE, "#9467bd", ORANGE, RED, "#333333"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for c, l, col in zip(cols, labels, colors):
        ser = SPY if c == "SPY" else RET4[c]
        w = cum_wealth(ser)
        ax.plot(w.index, w.values, label=f"{l}  {w.iloc[-1]:.2f}x", lw=1.8 if c != "S4_完整v2(含一致性降仓)" else 2.4, color=col)
    ax.set_title("图5  P3/P4 组合净值（1993–2026，月度调仓，扣单边 10bp 成本）", fontsize=11)
    ax.set_ylabel("净值（起点=1）")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    return save_png(fig, "fig5_p3_wealth")


def fig6_risk() -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    names = ["等权", "S1", "S2", "S3", "S4", "SPY"]
    cols = ["S0_10行业等权", "S1_三尺度倾斜", "S2_加波动率目标", "S3_加双闸门", "S4_完整v2(含一致性降仓)", "SPY"]
    dds = [max_drawdown(SPY if c == "SPY" else RET4[c]) * 100 for c in cols]
    bars = ax1.bar(names, dds, color=[RED if abs(v) > 30 else ORANGE for v in dds])
    for b, v in zip(bars, dds):
        ax1.text(b.get_x() + b.get_width() / 2, v - 1.2, f"{v:.1f}%", ha="center", va="top", fontsize=8)
    ax1.set_title("最大回撤对比（%）：风控层把回撤压到 -11.4%", fontsize=10)
    ax1.set_ylim(-58, 5)
    ax1.grid(axis="y", alpha=0.25)

    from src.data.ken_french import load_industry_49, load_ff5
    from src.data.fred import load_all, pit_monthly
    from src.backtest.portfolio import build_weights
    f = pit_monthly(load_all())
    i10 = load_industry_49(10)
    ff = load_ff5()
    idx = RET4.index.intersection(i10.index)
    bench = (ff["Mkt-RF"] + ff["RF"]).reindex(idx)
    credit = f["BAA10Y"].reindex(idx, method="ffill")
    o = build_weights(i10.reindex(idx), bench, None, None, credit)
    ax2.plot(idx, o["k_vol"], label="k_vol 波动率目标", lw=1.3, color=BLUE)
    ax2.plot(idx, o["k_gate"], label="k_gate 信用/趋势双闸门", lw=1.2, color=ORANGE)
    ax2.plot(idx, o["k_total"].rolling(6).mean(), label="k_total 总仓位（6M平滑）", lw=2, color=RED)
    ax2.set_title("L3 风控系数时间序列", fontsize=10)
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    return save_png(fig, "fig6_p3_risk")


def fig7_sensitivity() -> str:
    grid = D4["sensitivity_dev"]["grid"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    tvs = [0.08, 0.10, 0.12, 0.15, 0.20]
    tqs = [0.3, 0.4, 0.5, 0.6]
    for j, gt in enumerate([1.0, 1.5, 2.0]):
        mat = np.array([[grid[f"tv{tv}_tq{tq}_gt{gt}"] * 100 for tq in tqs] for tv in tvs])
        im = axes[j].imshow(mat, cmap="RdYlGn_r", vmin=-6, vmax=6, aspect="auto")
        axes[j].set_xticks(range(len(tqs)), [f"{q:.1f}" for q in tqs])
        axes[j].set_yticks(range(len(tvs)), [f"{v:.2f}" for v in tvs])
        axes[j].set_xlabel("Top 分位")
        axes[j].set_title(f"gate thr={gt}", fontsize=9)
        for i in range(len(tvs)):
            for k in range(len(tqs)):
                axes[j].text(k, i, f"{mat[i,k]:+.1f}", ha="center", va="center", fontsize=7, color="black")
    axes[0].set_ylabel("目标波动率")
    fig.suptitle("图7  开发集参数敏感性：相对 10 行业等权的年化超额（%）；60/60 为负", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="年化超额 %")
    return save_png(fig, "fig7_p4_sensitivity")


def fig8_four_markets() -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ms = ["US", "CN", "JP", "HK"]
    ics = [D5["es_predictivity"][m]["6M"]["spearman_ic"] for m in ms]
    bars = ax1.bar(ms, ics, color=[RED if v > 0 else GREEN for v in ics])
    for b, v in zip(bars, ics):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.006 if v > 0 else -0.006),
                 f"{v:+.3f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_title("四市场 ES 与未来 6M 收益 Spearman IC（均不显著）", fontsize=10)
    ax1.set_ylim(-0.18, 0.12)
    ax1.grid(axis="y", alpha=0.25)
    for c, lab, col in [("v2", "四市场 v2 组合", RED), ("equal", "四市场等权", "#7f7f7f"), ("US", "SPY", BLUE)]:
        w = cum_wealth(RET5[c].dropna())
        ax2.plot(w.index, w.values, label=lab, lw=1.9, color=col)
    ax2.set_title("P5 四市场组合净值（2008–2026，扣成本）", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    return save_png(fig, "fig8_p5_four_markets")


def fig9_split() -> str:
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    labels = ["等权", "S1", "S2", "S3", "S4", "SPY"]
    keys = ["S0_10行业等权", "S1_三尺度倾斜", "S2_加波动率目标", "S3_加双闸门", "S4_完整v2(含一致性降仓)", "SPY"]
    dev = [D4["split"]["dev_2015_11_2020_12"][k]["ann_ret"] * 100 for k in keys]
    val = [D4["split"]["val_2021_01_2026_10"][k]["ann_ret"] * 100 for k in keys]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, dev, 0.36, label="开发集 2015-11~2020-12", color=BLUE)
    ax.bar(x + 0.18, val, 0.36, label="验证集 2021-01~2026-10", color=ORANGE)
    for i, (a, b) in enumerate(zip(dev, val)):
        ax.text(i - 0.18, a + 0.25, f"{a:.1f}", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.25, f"{b:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("年化收益 %")
    ax.set_title("图9  预注册开发集 / 验证集一致性：风控层降收益在两个子样本均成立", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    return save_png(fig, "fig9_p4_split")


def main() -> None:
    imgs = [fig5_wealth(), fig6_risk(), fig7_sensitivity(), fig8_four_markets(), fig9_split()]
    rows = []
    for k, v in D4["variants"].items():
        rows.append(f"<tr><td>{k}</td><td>{v['ann_ret']*100:+.2f}%</td><td>{v['ann_vol']*100:.1f}%</td>"
                    f"<td>{v['sharpe']:+.2f}</td><td class='neg'>{v['max_dd']*100:+.1f}%</td>"
                    f"<td>{v['turnover_mean']:.2f}</td></tr>")
    bh = D4["benchmarks"]["SPY_buy_hold"]
    rows.append(f"<tr><td>SPY 买入持有</td><td>{bh['ann_ret']*100:+.2f}%</td><td>{bh['ann_vol']*100:.1f}%</td>"
                f"<td>{bh['sharpe']:+.2f}</td><td class='neg'>{bh['max_dd']*100:+.1f}%</td><td>0.00</td></tr>")
    cc4 = D4["cross_cycle_S4_vs_SPY"]
    cc3 = D4["cross_cycle_S3_vs_eq10"]
    p5_rows = []
    for m in ["US", "CN", "JP", "HK"]:
        r = D5["es_predictivity"][m]
        p5_rows.append(f"<tr><td>{m}（{r['coverage']}）</td><td>{r['n_es']}</td>"
                       f"<td>{r['6M']['spearman_ic']:+.3f}</td>"
                       f"<td>{r['6M']['top30_bot30']*100:+.2f}%</td>"
                       f"<td>{r['6M']['t']:+.2f}</td><td>{r['perm_6M']['p_two_sided']:.3f}</td></tr>")
    p5p = D5["portfolio"]
    h2 = D4["H2_industry_PES"]
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>跨周期模型 P3–P5 全量组合回测实证报告</title>
<style>
body{{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;max-width:1180px;margin:24px auto;padding:0 22px;color:#222;line-height:1.65}}
h1{{border-bottom:3px solid #1f77b4;padding-bottom:8px}} h2{{color:#1f4e79;margin-top:26px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
th,td{{border:1px solid #ddd;padding:6px 9px;text-align:center}} th{{background:#eef4fa}}
img{{max-width:100%;display:block;margin:12px auto;border:1px solid #eee}}
.box{{background:#f7f9fc;border-left:4px solid #1f77b4;padding:10px 14px;margin:12px 0}}
.pos{{color:#d62728;font-weight:600}} .neg{{color:#2ca02c;font-weight:600}}
code{{background:#f2f2f2;padding:1px 4px}} small{{color:#666}}
</style></head><body>
<h1>跨周期模型 v2 · P3–P5 全量组合回测实证报告</h1>
<p>样本：P3/P4 1993-01~2026-10（406 月，Ken French 10 行业 + FF5 + FRED PIT + 152 家 SEC XBRL 严格 PIT 基本面）；
P5 2008-01~2026-11（东财四市场真实 PUBLISH_DATE / 保守滞后 + Yahoo ETF）。均扣单边 10bp 成本。</p>

<div class="box"><b>总体裁决：风控有效、alpha 不显著，未通过「穿越周期」四条件。</b>
完整 v2（S4）把最大回撤从 10 行业等权 <b>-48.1%</b> / SPY <b>-50.8%</b> 压缩到 <b>-11.4%</b>，
但年化收益只有 <b>+5.42%</b>（等权 +11.19%、SPY +10.75%）；FF5 alpha 年化 <b>-0.24%（t=-0.37）</b>，
开发集 60 组参数敏感性相对等权正收益占比 <b>0%</b>，block bootstrap p=1.00。
因此 <b>v2 应定位为「风险预算与回撤控制框架」，不得宣称为跑赢基准的 alpha 策略</b>。</div>

<h2>1. P3 组合构建与消融实验（1993–2026）</h2>
<table><tr><th>策略变体</th><th>年化</th><th>年化波动</th><th>夏普</th><th>最大回撤</th><th>月均单边换手</th></tr>
{''.join(rows)}</table>
__IMG0__
<p>逐层消融可见：三尺度倾斜本身即降低收益（11.19%→8.79%）；波动率目标再降至 7.70%；
双闸门把回撤从 -37.2% 显著压至 <b>-24.3%</b>；一致性分级降仓进一步压至 <b>-11.4%</b>，但上行捕获仅 0.366。</p>
__IMG1__

<h2>2. P4 完整回测协议与预注册检验</h2>
<table><tr><th>检验</th><th>结果</th><th>裁决</th></tr>
<tr><td>穿越周期四条件（S4 vs SPY）</td><td>滚动36M正收益占比 {cc4['rolling36_pos_ratio']:.1%} ✓；回撤 -11.4% vs -50.8% 但单年回撤 -8.6%；上行捕获 {cc4['up_capture']:.2f} ✗ / 下行 {cc4['down_capture']:.2f}；基准大跌区间正收益 {cc4['n_pos_in_bad_bench']}/{cc4['n_bad_bench_12m']} ✗</td><td class="neg">未通过（3/4 不满足）</td></tr>
<tr><td>穿越周期四条件（S3 风控版 vs 等权）</td><td>上行捕获 {cc3['up_capture']:.2f} / 下行 {cc3['down_capture']:.2f}；大跌区间正收益 {cc3['n_pos_in_bad_bench']}/{cc3['n_bad_bench_12m']}</td><td class="neg">未通过</td></tr>
<tr><td>Block bootstrap（12M 块，1000 次）</td><td>S4 超额 vs 等权 = {D4['bootstrap_S4_excess_vs_eq10']['mean']*100:+.2f}%/月，p={D4['bootstrap_S4_excess_vs_eq10']['p_one_sided']:.3f}</td><td class="neg">不显著为负</td></tr>
<tr><td>FF5 归因（S4）</td><td>alpha 年化 {D4['ff5_attribution_S4']['alpha_ann']*100:+.2f}%（t={D4['ff5_attribution_S4']['alpha_t']:+.2f}）；Mkt β={D4['ff5_attribution_S4']['betas']['Mkt-RF']:.2f}；CMA β={D4['ff5_attribution_S4']['betas']['CMA']:+.2f}</td><td class="neg">无显著 alpha，主要是低beta+风控</td></tr>
<tr><td>参数敏感性（开发集 60 组）</td><td>相对等权正收益占比 {D4['sensitivity_dev']['positive_share']:.0%}</td><td class="neg">未达 70% 红线</td></tr>
<tr><td>H2 行业级 PES（152 家 SEC PIT）</td><td>PES Top30−Bot30 6M = {h2['PES_盈利扩张']['spread']*100:+.2f}%（t={h2['PES_盈利扩张']['t']:+.2f}，IC={h2['PES_盈利扩张']['spearman_ic']:+.3f}）</td><td class="neg">粗行业层无显著区分度</td></tr>
</table>
__IMG2__
__IMG4__
<p><b>与 exp03 的差异</b>：公司级「营收增长+毛利率上升」次年收益差 +14.47%（t=1.99），但聚合到 10 个 Ken French 行业后 PES 区分度归零。
说明盈利扩张的信息主要在<b>行业内个股选择</b>（L2），而非粗行业轮动（L1）；这与 SPEC v2 §3 中 L0 控 beta、L1 正交化残差、L2 取 alpha 的分工一致。</p>

<h2>3. P5 四市场验证（CN / US / JP / HK）</h2>
<table><tr><th>市场（PIT 覆盖）</th><th>ES 月数</th><th>6M Spearman IC</th><th>Top30−Bot30</th><th>t</th><th>置换检验 p</th></tr>
{''.join(p5_rows)}</table>
__IMG3__
<p>四市场国家层 ES 均<b>无显著预测力</b>（置换 p 0.197–0.913），再次印证红线 #7。
四市场 v2 组合（趋势 80% + ES 20% 倾斜 + 波动率目标 + 双闸门）年化 {p5p['four_market_v2']['ann_ret']*100:+.2f}%、回撤 {p5p['four_market_v2']['max_dd']*100:+.1f}%，
低于等权 {p5p['four_market_equal']['ann_ret']*100:+.2f}%（回撤 {p5p['four_market_equal']['max_dd']*100:+.1f}%）与 SPY {p5p['US_SPY']['ann_ret']*100:+.2f}%，
但回撤较等权收窄 {abs(p5p['four_market_v2']['max_dd']-p5p['four_market_equal']['max_dd'])*100:.1f}pp，bootstrap p={D5['bootstrap_vs_equal']['p_one_sided']:.3f}。</p>

<h2>4. 本地 MatrixOne 对接（可在原 Windows 环境执行）</h2>
<div class="box"><code>src/data/matrixone_bridge.py</code> 已通过 dry-run 自检：
提供 <code>load_from_connection(conn, market, start, cache_dir)</code> 读取
<code>stock.macro_timeseries</code> / <code>market_mergeindex</code> / <code>stockpriceus2</code> / <code>hangus2</code> / <code>adata_plus</code>，
自动对 <code>publish_date_estimated=1</code> 字段施加保守发布滞后，并体检 <code>bankuai</code> 全 NULL、
<code>amount</code> 大量为 0 等已知问题。另导出 <code>data/matrixone_seed_macro.csv</code>（{D5['n_pit_rows']} 条中的 4,066 条映射记录），
带东财真实 <code>PUBLISH_DATE</code>，可直接导入本地库替换估计发布日。</div>

<h2>5. 结论与修订建议</h2>
<ol>
<li><b>保留</b>：波动率目标 + 信用/趋势双闸门（回撤压缩效果在美股行业与四市场均稳定复现）；</li>
<li><b>降级</b>：三尺度一致性降仓（k_cons 使年化再降 1.8pp，性价比低，建议默认关闭或仅作极端状态保护）；</li>
<li><b>禁止</b>：ES / PES 用作仓位开关；粗行业层 PES 轮动；宣称「穿越周期」；</li>
<li><b>下一步</b>：把 L1 盈利扩张下沉到 L2 个股选择（公司级 PES 已在 exp03 显著），在本地全市场数据上验证；
并将 <code>publish_date_estimated</code> 替换为真实发布日后重跑 P5。</li>
</ol>
<small>局限：SEC 样本为 152 家代表性大盘股（幸存者偏差），四市场 ETF 代理指数，现金收益按统一近似；未含冲击成本与税费。所有参数在验证集打开前固定，未做挑选式汇报。</small>
</body></html>"""
    for i, b64 in enumerate(imgs):
        html = html.replace(f"__IMG{i}__", f'<img src="data:image/png;base64,{b64}"/>')
    out = RES / "report_p3_p5.html"
    out.write_text(html, encoding="utf-8")
    print(f"报告生成: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
