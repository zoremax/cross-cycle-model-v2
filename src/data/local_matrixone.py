"""用户本地 MatrixOne / parquet 数据接入适配器（接口 + 可选实现）。

SPEC v1 引用的本地资产位于 Windows 的 F:\\as\\backtrader\\us_strategy_system\\，
本沙箱无法直接访问。本模块定义统一的数据契约，使本地环境只需实现
`load_local()` 即可把 v2 的评分卡与回测引擎无缝接到：
  - stock.macro_timeseries（33 序列）
  - stock.market_mergeindex / data_cache/sector_index.parquet（DV/OV10/JIA）
  - stock.stockpriceus2 + stock.hangus2（板块映射）
  - stock.adata_plus / fundamental_school.parquet（估值）

⚠️ 本地 macro_timeseries 的 publish_date_estimated=1 占 100%，
接入 v2 时必须走 `apply_conservative_lag()` 或改用 ALFRED vintages。
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

LOCAL_LAG_DAYS = {
    "pmi": 7,
    "cpi_yoy": 35, "core_cpi_yoy": 35, "nonfarm_payrolls": 7,
    "unemployment_rate": 7, "ism_manufacturing_pmi": 7, "ism_services_pmi": 7,
    "consumer_confidence": 35, "gdp_qoq_annualized": 95, "gdp_level": 95,
    "fed_funds_rate": 1, "us_10y_yield": 1, "us_2y_yield": 1,
    "vix": 1, "aaa_oas": 1, "baa_oas": 1, "credit_spread_baa_aaa": 1,
    "m2_yoy": 35, "pce_yoy": 35,
}


def apply_conservative_lag(df: pd.DataFrame, field_col: str = "field",
                           date_col: str = "observation_date") -> pd.DataFrame:
    """把 observation_date 平移到保守发布日，消除 estimated publish_date 的前视风险。"""
    out = df.copy()
    lag = out[field_col].map(LOCAL_LAG_DAYS).fillna(35)
    out["pit_date"] = pd.to_datetime(out[date_col]) + pd.to_timedelta(lag, unit="D")
    return out


def load_local_parquet(cache_dir: str | Path) -> dict[str, pd.DataFrame]:
    """若本地缓存目录可访问，则加载 v1 已有的核心 parquet。"""
    p = Path(cache_dir)
    files = {
        "bars": "processed/year=*/bars.parquet",
        "sector_index": "sector_index.parquet",
        "fundamental_school": "fundamental_school.parquet",
        "macro_regime": "macro_regime.parquet",
        "valuation_panel": "valuation_panel.parquet",
        "option_iv_surface": "option_iv_surface.parquet",
    }
    out = {}
    for key, pat in files.items():
        hits = sorted(p.glob(pat))
        if hits:
            out[key] = pd.concat([pd.read_parquet(f) for f in hits], ignore_index=True)
    return out


def make_local_macro_timeseries(conn, market: str = "us") -> pd.DataFrame:
    """通过 SQLAlchemy / pymysql 连接读取 stock.macro_timeseries 并做 PIT 平移。"""
    q = """
    SELECT market, field, observation_date, publish_date, publish_date_estimated,
           value, unit, source
    FROM stock.macro_timeseries
    WHERE market = :m
    ORDER BY field, observation_date
    """
    return apply_conservative_lag(pd.read_sql(q, conn, params={"m": market}))
