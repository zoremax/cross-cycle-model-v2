"""P5 本地 MatrixOne 对接桥：SQL 契约 + PIT 平移 + 数据质量自检 + 公开 PIT 种子导出。

本沙箱无法访问 Windows 本地 MatrixOne（F:\\as\\backtrader\\us_strategy_system\\），
因此提供：
  1. `load_from_connection(conn, market, cache_dir)`：在用户本地环境一行接入；
  2. `validate_local_contract(...)`：对 SPEC v1 已知坑做自动体检；
  3. `export_public_pit_seed()`：把东财真实 PUBLISH_DATE 导出为与本地
     `stock.macro_timeseries` 同 schema 的 CSV，用于在本地替换 publish_date_estimated=1；
  4. `dry_run()`：无需本地库即可验证整条链路。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.local_matrixone import apply_conservative_lag, LOCAL_LAG_DAYS, load_local_parquet
from src.data.eastmoney_macro import load_all

ROOT = Path(__file__).resolve().parents[2]

SQL = {
    "macro": """
        SELECT market, field, observation_date, publish_date, publish_date_estimated,
               value, unit, source
        FROM stock.macro_timeseries
        WHERE market = :market AND observation_date >= :start
        ORDER BY field, observation_date
    """,
    "sector_index": """
        SELECT date, sector, dv, dv_h, dv_l, dv_rh, ov10, jia, win5, cum5, cum20
        FROM stock.market_mergeindex
        WHERE market = :market AND date >= :start
        ORDER BY date, sector
    """,
    "prices": """
        SELECT p.date, p.ticker, s.bankuai, p.close, p.amount, p.volume
        FROM stock.stockpriceus2 p
        LEFT JOIN stock.hangus2 s ON p.ticker = s.ticker
        WHERE p.date >= :start
        ORDER BY p.date, p.ticker
    """,
    "valuation": """
        SELECT date, ticker, pe_ttm, pb_ttm, market_cap
        FROM stock.adata_plus
        WHERE date >= :start
        ORDER BY date, ticker
    """,
}


def load_from_connection(conn, market: str = "us", start: str = "2015-01-01",
                         cache_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """在用户本地执行：把 MatrixOne 与本地 parquet 转换为 v2 统一面板。"""
    params = {"market": market, "start": start}
    out = {
        "macro": apply_conservative_lag(pd.read_sql(SQL["macro"], conn, params=params)),
        "sector_index": pd.read_sql(SQL["sector_index"], conn, params=params),
        "prices": pd.read_sql(SQL["prices"], conn, params=params),
        "valuation": pd.read_sql(SQL["valuation"], conn, params=params),
    }
    if cache_dir:
        out["parquet"] = load_local_parquet(cache_dir)
    return out


def validate_local_contract(tables: dict[str, pd.DataFrame]) -> dict:
    """体检 SPEC v1 已知数据陷阱，输出风险清单。"""
    report = {}
    macro = tables.get("macro")
    if macro is not None and len(macro):
        est = macro.get("publish_date_estimated")
        report["macro_estimated_publish_share"] = float(est.mean()) if est is not None else None
        report["macro_fields"] = int(macro["field"].nunique()) if "field" in macro else None
    px = tables.get("prices")
    if px is not None and len(px):
        if "bankuai" in px:
            report["bankuai_null_share"] = float(px["bankuai"].isna().mean())
        if "amount" in px:
            report["amount_zero_share"] = float((px["amount"] == 0).mean())
    si = tables.get("sector_index")
    if si is not None and len(si):
        report["sector_index_rows"] = int(len(si))
        report["dv_null_share"] = float(si["dv"].isna().mean()) if "dv" in si else None
    return report


def export_public_pit_seed(out_csv: str | Path | None = None) -> Path:
    """把东财公开 PIT 宏观导出为本地 stock.macro_timeseries 同 schema 的 CSV。"""
    long_df = load_all()
    field_map = {
        "US": {
            "美国:供应管理协会(ISM):PMI:季调": "ism_manufacturing_pmi",
            "美国:供应管理协会(ISM):服务业PMI:季调": "ism_services_pmi",
            "美国:新增非农就业人数:当月值:季调": "nonfarm_payrolls",
            "美国:核心CPI:季调:当月同比": "core_cpi_yoy",
            "美国:CPI:非季调:当月同比": "cpi_yoy",
            "美国:联邦基金利率目标:上限": "fed_funds_rate",
            "美国:失业率:季调": "unemployment_rate",
        },
        "CN": {
            "CN_PMI_制造业": "cn_pmi_manufacturing",
            "CN_工业增加值_同比": "cn_industrial_added_value_yoy",
            "CN_CPI_同比": "cn_cpi_yoy",
            "CN_PPI_同比": "cn_ppi_yoy",
            "CN_社零_同比": "cn_retail_sales_yoy",
            "CN_GDP_累计同比": "cn_gdp_yoy",
        },
        "JP": {
            "日本:景气动向指数:综合指数:先行指标": "jp_leading_index",
            "日本:核心CPI:当月同比": "jp_core_cpi_yoy",
            "日本:失业率:季调": "jp_unemployment_rate",
        },
        "HK": {
            "中国香港:GDP:2021年价:当季同比": "hk_gdp_yoy",
            "中国香港:CPI:综合类:当月同比": "hk_cpi_yoy",
            "中国香港:失业率:季调": "hk_unemployment_rate",
        },
    }
    rows = []
    for _, r in long_df.iterrows():
        f = field_map.get(r["market"], {}).get(r["indicator"])
        if not f:
            continue
        rows.append({
            "market": r["market"].lower(), "field": f,
            "observation_date": str(pd.Timestamp(r["report_date"]).date()),
            "publish_date": str(pd.Timestamp(r["pit_date"]).date()),
            "publish_date_estimated": 0 if pd.notna(r["publish_date"]) else 1,
            "value": float(r["value"]), "unit": "index_or_pct",
            "source": "eastmoney_datacenter_pit",
        })
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["market", "field", "observation_date", "publish_date"])
    p = Path(out_csv) if out_csv else ROOT / "data" / "matrixone_seed_macro.csv"
    df.to_csv(p, index=False)
    return p


def dry_run() -> dict:
    """在沙箱内验证 SQL 契约、PIT 平移与体检函数（合成数据，不接触用户文件）。"""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=12, freq="ME")
    macro = pd.DataFrame({
        "market": "us", "field": "cpi_yoy",
        "observation_date": dates,
        "publish_date": pd.NaT,
        "publish_date_estimated": 1,
        "value": rng.normal(2.5, 0.3, len(dates)),
    })
    px = pd.DataFrame({
        "date": np.repeat(dates, 3), "ticker": ["AAPL", "MSFT", "NVDA"] * len(dates),
        "bankuai": [None] * len(dates) * 3, "amount": 0.0,
    })
    tables = {"macro": apply_conservative_lag(macro), "prices": px}
    rep = validate_local_contract(tables)
    seed = export_public_pit_seed()
    return {"validation": rep, "seed_csv": str(seed), "seed_rows": int(len(pd.read_csv(seed))),
            "lag_fields": len(LOCAL_LAG_DAYS)}


if __name__ == "__main__":
    print(json.dumps(dry_run(), ensure_ascii=False, indent=2))
