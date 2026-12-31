# 可用公开资源清单与验证结果（2026-12-31 实测）

> 目标：替代/补齐 SPEC v1 标注的 P0/P1 阻塞项，使模型在**无 Wind / CRSP / Compustat / 付费 PMI** 的条件下也能完整实现与回测。

## 1. 实测连通性总表

| 资源 | 端点 | 状态 | 覆盖范围 | 成本 | 解决 SPEC 的哪个缺口 |
|---|---|---|---|---|---|
| **FRED CSV** | `fred.stlouisfed.org/graph/fredgraph.csv?id={ID}&cosd=1990-01-01` | ✅ 26/26 序列 HTTP 200 | 美国宏观 1990–2026，日/月/季 | 免费、免 key | L0 国家层；替代缺失的 PMI |
| **ALFRED** | `alfred.stlouisfed.org/graph/alfredgraph.csv?id={ID}` | ⚠️ 可连，但 `NAPM` 已下架(404) | FRED 序列的历史修订版本(vintage) | 免费 | **P1 前视偏差的彻底解法** |
| **SEC EDGAR companyfacts** | `data.sec.gov/api/xbrl/companyfacts/CIK##########.json` | ✅ HTTP 200 | 10,315 家美股全量 XBRL 基本面 | 免费，需合规 UA | **P0 美股基本面全缺 + P1 发布日估计** |
| **SEC EDGAR ticker map** | `www.sec.gov/files/company_tickers.json` | ✅ HTTP 200，10,315 条 | ticker ↔ CIK 映射 | 免费 | 同上 |
| **Ken French Data Library** | `mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/*.zip` | ✅ 49/10 行业组合、FF3/FF5、投资排序组合 HTTP 200 | 1926–2026-10，月度更新 | 免费 | **L1 行业收益基准 + 投资异象(CMA)检验** |
| **Yahoo Finance chart** | `query1.finance.yahoo.com/v8/finance/chart/{TICKER}?interval=1mo` | ✅ HTTP 200 | 全球 ETF/指数 1990–2026，含分红调整 | 免费，非商用 | 国家层指数收益、行业 ETF |
| **Sina US 日线** | `stock.finance.sina.com.cn/usstock/api/jsonp.php/.../US_MinKService.getDailyK` | ✅ HTTP 200，638KB | 美股日线自 2001 | 免费 | 日频价格备份 |
| **World Bank API** | `api.worldbank.org/v2/country/US;CN;JP;HK/indicator/NY.GDP.MKTP.KD.ZG` | ✅ HTTP 200 | 跨国年度 GDP 增速等 | 免费 | CN/HK/JP 的 L0 基础数据 |
| **Stooq** | `stooq.com/q/d/l/?s=spy.us&i=d` | ⚠️ 返回 JS 验证页 | — | 免费 | 不可直接脚本化，弃用 |
| **OECD SDMX** | `sdmx.oecd.org/public/rest/dataflow/OECD.ECO.MPD/` | ⚠️ 服务在线，但该 dataflow 仅房价（`DSD_AN_HOUSE_PRICES`），无月度宏观 | — | 免费 | 弃用，改用东财 |
| **东方财富宏观（四市场）** | `datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_ECONOMICVALUE_{USA,HK,JPAN}` | ✅ **HTTP 200，带真实 `PUBLISH_DATE`** | US 22 / HK 9 / JP 5 指标，2008–2026 | 免费、免 key | **P5 四市场 L0 严格 PIT** |
| **东方财富中国宏观** | `RPT_ECONOMY_{PMI,CPI,PPI,INDUS_GROW,ASSET_INVEST,TOTAL_RETAIL,GDP}` | ✅ HTTP 200（无 PUBLISH_DATE，按保守滞后） | CN 8 指标，2006–2026 | 免费、免 key | **CN 的 L0 月度数据** |
| **SEC companyconcept** | `data.sec.gov/api/xbrl/companyconcept/CIK##########/us-gaap/{tag}.json` | ✅ HTTP 200（每 tag 约 15KB） | 单公司单标签，比 companyfacts 轻量 100 倍 | 免费，需合规 UA | **152 家公司行业级 PIT 面板** |
| **Ken French SIC 映射** | `.../ftp/Siccodes10.zip` | ✅ HTTP 200 | SIC → 10 行业官方映射 | 免费 | **SEC 公司自动归类到行业组合** |
| **东方财富 push2his** | `push2his.eastmoney.com/api/qt/stock/kline/get` | ❌ 502（本环境） | A股/美股 K 线 | 免费 | 行情用 Yahoo 替代 |
| **S&P Global PMI** | 订阅制 | ❌ 付费 | 40+ 经济体 PMI | 付费 | **ISM/PMI 在 FRED 已下架，免费替代见下** |

## 2. 关键发现：SPEC v1 的「P1 数据齐、可立即开始」不成立

SPEC §4.2 把 `z(PMI)` 作为扩张度第一权重、§8 称 P1「✅ 数据齐」；但实测：

- FRED 的 `NAPM`（ISM 制造业 PMI）及其分项 `NAPMOI / NAPMNEWO / NAPMAPP` 均返回 **404**；ALFRED 亦无 vintage。
- S&P Global 各国 PMI 为**订阅制**，不能免费批量获取历史 PIT 序列。
- 中国官方 PMI 可从国家统计局获取，但与美国 ISM 口径不同，不能直接合并 z-score。

**替代方案（已在 v2 实现）**：用 FRED 免费且可 PIT 对齐的实体扩张代理组合替代 PMI：
`INDPRO`（工业生产）+ `MANEMP`（制造业就业）+ `CUMFNS`（产能利用率）+ `ISRATIO`（库存销售比）+ `HOUST/PERMIT`（建筑）+ `PAYEMS`（非农就业）。

## 3. 已验证的 FRED 26 条序列（1990 起）

| 类别 | 序列 ID | 频率 | 经济含义 |
|---|---|---|---|
| 增长 | `GDPC1`, `INDPRO`, `MANEMP`, `PAYEMS`, `UMCSENT` | 季/月 | 产出、就业、信心 |
| 产能与库存 | `CUMFNS`, `ISRATIO`, `HOUST`, `PERMIT` | 月 | 产能利用率、库销比、建筑周期(T2) |
| 价格 | `CPIAUCSL`, `CPILFESL`, `PCEPI`, `T10YIE` | 月/日 | 通胀、核心通胀、通胀预期 |
| 货币与利率 | `DFF`, `GS10`, `GS2`, `T10Y2Y`, `M2SL`, `WALCL`, `DTWEXBGS` | 日/月 | 政策利率、期限结构、流动性、美元 |
| 信用与风险 | `BAMLH0A0HYM2`, `BAA10Y`, `VIXCLS`, `ICSA` | 日/周 | 高收益 OAS、企业债利差、波动率、初请 |
| 市场 | `SP500` | 日 | 基准指数 |

⚠️ `fredgraph.csv` 返回**最新修订值**，不是初值。保守发布滞后：日频 1 天、月频 35 天、季频 95 天；严格 PIT 需 ALFRED vintages。

⚠️ **实测重要限制**：FRED 对 ICE BofA 系列 `BAMLH0A0HYM2`（高收益债 OAS）**仅提供近 3 年**（2023-12 起，793 行），无法用于 1990–2026 回测。长样本信用利差必须使用 `BAA10Y`（1990-01 起，9652 行，完整）。`DTWEXBGS` 自 2006 起、`T10YIE` 自 2003 起、`WALCL` 自 2002 起。Yahoo chart API 需在 curl 中显式提供 `User-Agent`，否则下载失败。

## 4. SEC EDGAR 关键 XBRL 标签（实测 AAPL 通过）

| 维度 | us-gaap 标签 | 用途 |
|---|---|---|
| 营收 | `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet` | L1/L2 营收增速（注意公司会换 tag，必须跨 tag 合并） |
| 资本开支 | `PaymentsToAcquirePropertyPlantAndEquipment`, `CapitalExpenditures` | Capex 增速、Capex/营收 |
| 盈利 | `GrossProfit`, `OperatingIncomeLoss`, `NetIncomeLoss` | 毛利率趋势、ROE |
| 资产 | `Assets`, `StockholdersEquity` | 资产增长率（Ken French INV 定义）、估值 PB |

每条 fact 含 `filed`（真实报送日）、`start/end`、`accn`、`form`，可构造**严格无前视**的 PIT 基本面面板（实测：AAPL 在 `2020-01-01` 只看到 2019-10-31 报送的 FY2019 数据，在 `2023-01-01` 只看到 2022-10-28 报送的 FY2022 数据）。

**合规要求**：User-Agent 必须含可识别主体与联系方式；请求速率 ≤10 req/s（本实现 0.15s 节流 + 本地缓存）。

## 5. Ken French 已下载文件

| 文件 | 内容 | 样本 |
|---|---|---|
| `49_Industry_Portfolios.csv` | 49 行业等权/市值加权月收益 | 1926-07 ~ 2026-10 |
| `10_Industry_Portfolios.csv` | 10 行业组合 | 1926-07 ~ 2026-10 |
| `Portfolios_Formed_on_INV.csv` | 按总资产增长率排序组合（Lo30/Hi30 等） | 1963-07 ~ 2026-10 |
| `F-F_Research_Data_Factors.csv` | FF3 + RF | 1926-07 ~ 2026-10 |
| `F-F_Research_Data_5_Factors_2x3.csv` | FF5（含 RMW 盈利、CMA 投资） | 1963-07 ~ 2026-10 |
| `Siccodes10.txt` | SIC 四位码 → 10 行业官方映射（Other 为兜底） | 静态 |

⚠️ Ken French 明确说明：**历史收益每月随 CRSP 修订而重建**，因此仅适合作为「已实现收益基准/因子检验」，不能当作实时可交易信号的历史 PIT 报价。

## 6. 与原本地资产的对接

`src/data/local_matrixone.py` 定义了基础契约；`src/data/matrixone_bridge.py` 提供可直接执行的桥接层（已通过 dry-run 自检）：

| 能力 | 说明 |
|---|---|
| `load_from_connection(conn, market, start, cache_dir)` | 读取 `stock.macro_timeseries` / `market_mergeindex` / `stockpriceus2` JOIN `hangus2` / `adata_plus` + 本地 parquet |
| `validate_local_contract(tables)` | 自动体检 `publish_date_estimated=1` 占比、`bankuai` 全 NULL 占比、`amount=0` 占比、`dv` 缺失率 |
| `export_public_pit_seed()` | 导出 `data/matrixone_seed_macro.csv`（4,066 条带真实 `PUBLISH_DATE` 的东财记录），可直接导入本地 `stock.macro_timeseries` 替换估计发布日 |

原 Windows 环境需接入：
- `stock.macro_timeseries`（33 序列，`publish_date_estimated=1` 占 100%，必须保守滞后）
- `data_cache/sector_index.parquet`（DV/OV10/JIA，50 板块）
- `stock.stockpriceus2` + `stock.hangus2`（板块映射，避免 `bankuai` 全 NULL）
- `stock.adata_plus` / `fundamental_school.parquet`（仅 A 股估值）

## 7. 可继续扩展的免费资源（实测状态）

- **中国国家统计局 NBS**：`data.stats.gov.cn/easyquery.htm` ❌ 本环境 403（WAF），已改用东财 `RPT_ECONOMY_*` 报表
- **日本 e-Stat**：`api.e-stat.go.jp` 需 key；日本月度 PIT 已由东财 `RPT_ECONOMICVALUE_JPAN` 覆盖（5 指标，降维）
- **香港政府统计处**：`censtatd.gov.hk`；香港月度 PIT 已由东财 `RPT_ECONOMICVALUE_HK` 覆盖（9 指标）
- **IMF IFS / BIS Statistics**：跨国月度利率、信贷、杠杆率（未实测）
- **ALFRED vintage**：彻底解决 FRED 修订前视（当前用保守滞后近似）

## 8. 本轮未能找到 / 仍阻塞的资源

| 缺口 | 状态 | 说明 |
|---|---|---|
| 美股实时 PIT 估值（PE/PB/PS 历史序列） | 部分解决 | SEC XBRL 提供 EPS/权益，但需配 PIT 价格自算，且流通股数需 10-Q/10-K 封面 XBRL `EntityCommonStockSharesOutstanding` |
| 行业级营收 / Capex 增速（官方口径） | 部分解决 | 由 152 家 SEC 公司基本面按 Ken French SIC 映射聚合自算，非官方统计口径 |
| 跨国统一 PIT 宏观初值 | 部分解决 | **已用东财 PUBLISH_DATE（US/HK/JP）+ 保守滞后（CN）跑通四市场**；但 JP/HK 指标维度偏少（4–6 个），CN 缺真实发布日 |
| 个股 PIT 复权价格（全市场、含退市股） | 未解决 | Yahoo 存在幸存者偏差且无退市股；CRSP 需付费 |
| 全市场 SEC 基本面（10,315 家 vs 当前 152 家） | 部分解决 | `companyconcept` 接口轻量可用，扩展受限于请求时间；行业级 PES 用 152 家已覆盖全部 10 行业 |
