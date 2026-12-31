"""东方财富宏观数据中心适配器 —— 四市场 PIT 宏观（含真实 PUBLISH_DATE）。

已实测可用报表：
  US: RPT_ECONOMICVALUE_USA（22 指标，含 PUBLISH_DATE）
  HK: RPT_ECONOMICVALUE_HK （9 指标，含 PUBLISH_DATE）
  JP: RPT_ECONOMICVALUE_JPAN（5 指标，含 PUBLISH_DATE）
  CN: RPT_ECONOMY_PMI / CPI / PPI / INDUS_GROW / ASSET_INVEST / TOTAL_RETAIL / GDP
      （无 PUBLISH_DATE，按保守发布滞后平移：月频 35 天、PMI 7 天、季频 95 天）

设计原则（SPEC v2 红线 #2）：
  - 决策日 asof 只能使用 pit_date <= asof 的观测；
  - 东财 PUBLISH_DATE 是真实发布日，优先于任何估计；
  - 无 PUBLISH_DATE 的中国报表使用保守滞后，不使用 publish_date_estimated。
"""
from __future__ import annotations

import json
from pathlib import Path
import urllib.parse
import urllib.request
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "eastmoney"
API = "https://datacenter-web.eastmoney.com/api/data/v1/get"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"

REPORTS = {
    "US": ["RPT_ECONOMICVALUE_USA"],
    "HK": ["RPT_ECONOMICVALUE_HK"],
    "JP": ["RPT_ECONOMICVALUE_JPAN"],
    "CN": [
        "RPT_ECONOMY_PMI", "RPT_ECONOMY_CPI", "RPT_ECONOMY_PPI",
        "RPT_ECONOMY_INDUS_GROW", "RPT_ECONOMY_ASSET_INVEST",
        "RPT_ECONOMY_TOTAL_RETAIL", "RPT_ECONOMY_GDP",
    ],
}

# 中国报表 value 列映射 + 保守滞后天数
CN_SPEC = {
    "RPT_ECONOMY_PMI": [("CN_PMI_制造业", "MAKE_INDEX", 7), ("CN_PMI_非制造业", "NMAKE_INDEX", 7)],
    "RPT_ECONOMY_CPI": [("CN_CPI_同比", "NATIONAL_SAME", 35)],
    "RPT_ECONOMY_PPI": [("CN_PPI_同比", "BASE_SAME", 35)],
    "RPT_ECONOMY_INDUS_GROW": [("CN_工业增加值_同比", "BASE_SAME", 35)],
    "RPT_ECONOMY_ASSET_INVEST": [("CN_固定资产投资_累计同比", "BASE_SAME", 35)],
    "RPT_ECONOMY_TOTAL_RETAIL": [("CN_社零_同比", "RETAIL_TOTAL_SAME", 35)],
    "RPT_ECONOMY_GDP": [("CN_GDP_累计同比", "SUM_SAME", 95)],
}


def _fetch_page(report: str, page: int, page_size: int = 500) -> dict:
    q = urllib.parse.urlencode({
        "reportName": report, "columns": "ALL", "pageNumber": page,
        "pageSize": page_size, "sortColumns": "REPORT_DATE", "sortTypes": "-1",
    })
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_report(report: str, force: bool = False) -> pd.DataFrame:
    p = CACHE / f"{report}.csv"
    if p.exists() and not force:
        return pd.read_csv(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    data = _fetch_page(report, 1)
    res = data.get("result") or {}
    rows = list(res.get("data") or [])
    pages = int(res.get("pages") or 1)
    for pg in range(2, pages + 1):
        try:
            part = (_fetch_page(report, pg).get("result") or {}).get("data") or []
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
            part = (_fetch_page(report, pg).get("result") or {}).get("data") or []
        rows.extend(part)
    df = pd.DataFrame(rows)
    df.to_csv(p, index=False)
    return df


def _normalize(report: str, df: pd.DataFrame) -> pd.DataFrame:
    """统一为 market/indicator/report_date/publish_date/pit_date/value。"""
    if report.startswith("RPT_ECONOMICVALUE_"):
        mkt = {"RPT_ECONOMICVALUE_USA": "US", "RPT_ECONOMICVALUE_HK": "HK",
               "RPT_ECONOMICVALUE_JPAN": "JP"}[report]
        out = pd.DataFrame({
            "market": mkt,
            "indicator": df["INDICATOR_NAME"].astype(str),
            "report_date": pd.to_datetime(df["REPORT_DATE"], errors="coerce"),
            "publish_date": pd.to_datetime(df["PUBLISH_DATE"], errors="coerce"),
            "value": pd.to_numeric(df["VALUE"], errors="coerce"),
        })
        # 真实发布日；个别缺失时回退 REPORT_DATE + 35 天
        out["pit_date"] = out["publish_date"].fillna(out["report_date"] + pd.Timedelta(days=35))
        return out.dropna(subset=["report_date", "value"])

    out_rows = []
    for ind, col, lag in CN_SPEC[report]:
        sub = df[["REPORT_DATE", col]].dropna().copy()
        sub.columns = ["report_date", "value"]
        sub["report_date"] = pd.to_datetime(sub["report_date"], errors="coerce")
        sub["market"] = "CN"
        sub["indicator"] = ind
        sub["publish_date"] = pd.NaT
        sub["pit_date"] = sub["report_date"] + pd.Timedelta(days=lag)
        sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
        out_rows.append(sub.dropna(subset=["report_date", "value"]))
    return pd.concat(out_rows, ignore_index=True)


def load_all() -> pd.DataFrame:
    """加载全部四市场 PIT 宏观长表。"""
    frames = []
    for mkt, reps in REPORTS.items():
        for rep in reps:
            try:
                raw = fetch_report(rep)
                frames.append(_normalize(rep, raw))
            except Exception as e:  # noqa: BLE001
                print(f"WARN {rep}: {e}")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["market", "indicator", "report_date"]).reset_index(drop=True)


def pit_monthly(long_df: pd.DataFrame, months: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """按月末 asof 生成各市场 PIT 面板（只用 pit_date <= asof 的最新观测）。

    对每个 (market, indicator) 按真实发布日 pit_date 建索引再 ffill 到月末，
    确保任何决策日都看不到尚未发布的观测。
    """
    panels = {}
    for mkt, grp in long_df.groupby("market"):
        wide = {}
        for ind, s in grp.groupby("indicator"):
            s = s.sort_values(["report_date", "pit_date"])
            pit_s = pd.Series(s["value"].values, index=pd.to_datetime(s["pit_date"].values))
            pit_s = pit_s[~pit_s.index.duplicated(keep="last")].sort_index()
            wide[ind] = pit_s.reindex(months, method="ffill")
        panels[mkt] = pd.DataFrame(wide, index=months)
    return panels


if __name__ == "__main__":
    df = load_all()
    print("PIT 长表:", df.shape)
    print(df.groupby(["market", "indicator"]).agg(
        n=("value", "size"), first=("report_date", "min"), last=("report_date", "max"),
        has_pub=("publish_date", lambda s: s.notna().mean())
    ).to_string())
