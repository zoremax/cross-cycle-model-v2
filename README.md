# 穿越周期模型 v2 · 证据校准与全量回测原型

对 `cross_cycle_model_SPEC_v1.md` 的批判性审查、规格修订与 P0–P5 公开数据实证实现。

## 交付物

| 文件 | 内容 |
|---|---|
| `SPEC_v2.md` | 证据校准后的完整规格书（修订公式、PIT 契约、回测协议、8 条红线、§11 全部实证结果） |
| `CRITIQUE_v1.md` | 6 个攻击点 + 10 问逐条裁决，附证据强度分级 |
| `RESOURCES.md` | 已实测的公开数据源清单、字段映射、发布滞后契约与仍存缺口 |
| `results/report.html` | P0–P2 可视化实证报告（4 图内嵌） |
| `results/report_p3_p5.html` | **P3–P5 全量组合回测报告**（5 图内嵌：净值、回撤/风控系数、参数敏感性热力图、四市场验证、样本内外） |
| `results/exp01..exp05*.json` / `*.csv` | 五组实证原始输出、SEC PIT 基本面面板、净值与权重 |
| `src/` + `scripts/` | 可复现的数据适配器、特征层、组合构建、回测引擎与报告脚本 |

## 核心结论

1. **「Capex 增速 > 0 = 扩张可重仓」被证伪**：SEC PIT 面板（319 公司-年度）次年收益差 **-7.18%（t=-2.39）**；改为「营收增长 + 毛利率上升」后 **+14.47%（t=+1.99）**。Ken French 投资排序：低投资组 11 年回撤 -20.1% vs 高投资组 -32.9%。
2. **「扩张度 ≥ 0.7 才持仓」被证伪**：ES_v2 有 6M/12M 预测力（Top−Bot +4.68%, t=3.99），但用作二元开关 q70 年化 **-1.08%**（SPY +10.63%）。四市场东财 ES 6M IC −0.112~+0.057，置换检验 p=0.20–0.91，均不显著。
3. **「周期下行空仓」被证伪**：衰退期 SPY 未来 6M 均值 +6.83%，ES_v2 在衰退期方向反向（t=-3.09）。
4. **P3/P4 全量回测：风控有效，alpha 不显著，未通过「穿越周期」**：152 家 SEC PIT 行业 PES + 三尺度一致性 + 波动率目标 + 双闸门，完整 v2（S4）最大回撤从等权 -48.1% 压到 **-11.4%**，但年化仅 **+5.42%**（等权 +11.19%、SPY +10.75%），FF5 alpha **-0.24%（t=-0.37）**，开发集 60 组参数敏感性相对等权正收益占比 **0%**，穿越周期四条件仅满足 1/4（上行捕获 0.366，基准大跌区间 0 个正收益）。结论：**风险预算框架，不是 alpha 策略**。
5. **P5 四市场已跑通**：新找到东方财富 `RPT_ECONOMICVALUE_USA / HK / JPAN`（真实 `PUBLISH_DATE`）+ 中国 7 张宏观报表（保守滞后），共 9,679 条 PIT 记录；四市场 v2 组合回撤 -32.5% vs 等权 -47.3%，但年化 2.46% vs 5.06%，未跑赢等权。

## 复现

```bash
cd cross_cycle_v2                              # 或本仓库根目录
python3.11 -m pip install numpy pandas matplotlib scipy   # 依赖
python3.11 scripts/fetch_all.py                # FRED / Yahoo / World Bank
python3.11 src/data/eastmoney_macro.py         # 四市场 PIT 宏观（真实 PUBLISH_DATE）
python3.11 src/data/sec_industry.py            # 152 家 SEC companyconcept + SIC10 映射（限速合规）
python3.11 scripts/exp01_investment.py         # 投资异象反证
python3.11 scripts/exp02_macro_regime.py       # ES v1/v2/PCA + regime
python3.11 scripts/exp03_sec_fundamentals.py   # 公司级 SEC PIT 对照
python3.11 scripts/exp04_p3_p4_backtest.py     # P3/P4 全量组合回测（成本/bootstrap/敏感性/FF5）
python3.11 scripts/exp05_p5_four_markets.py    # P5 四市场验证
python3.11 src/data/matrixone_bridge.py        # MatrixOne 对接桥 dry-run + 种子 CSV 导出
python3.11 src/report/make_report.py           # results/report.html
python3.11 src/report/make_report_p3_p5.py     # results/report_p3_p5.html
```

依赖：`pandas`, `numpy`, `matplotlib`（均已预装）；全部公开数据源免密钥。SEC EDGAR 请求需合规 `User-Agent` 且限速 ≤10 req/s。

## 原 Windows 环境对接

- `src/data/matrixone_bridge.py`：`load_from_connection(conn, market, start, cache_dir)` 一行接入 MatrixOne 与本地 parquet；`validate_local_contract()` 自动体检 `publish_date_estimated=1`、`bankuai` 全 NULL、`amount=0`；`export_public_pit_seed()` 已导出 `data/matrixone_seed_macro.csv`（4,066 条带真实 `PUBLISH_DATE`），可直接导入本地库替换估计发布日。
- `src/data/local_matrixone.py`：保守发布滞后与 parquet 加载契约。

## 仍存局限与下一步

- 扩至全市场 SEC 公司 + CRSP/Compustat 退市股以消除幸存者偏差（当前 152 家代表性大盘股）。
- 严格 ALFRED vintage 宏观初值（当前为保守发布滞后近似）。
- 将 PES 下沉到 L2 个股选择（exp03 公司级显著、exp04 粗行业级不显著），在本地全市场数据上复核。
- 接入本地 DV/OV10/JIA 与四市场真实指数后重跑 P5，并按预注册协议仅运行一次验证集。
