"""SEC 行业级 PIT 基本面面板（严格 filed 报送日，映射到 Ken French 10 行业）。

与 exp03 的 40 家手工名单不同，本模块：
  1. 使用 SEC 官方 companyconcept 轻量接口（每 tag 仅十几 KB）扩展到 100+ 家；
  2. 用 SEC submissions 的真实 SIC + Ken French 官方 Siccodes10.txt 自动映射行业；
  3. 按 filed <= asof 严格 PIT 聚合到行业级 PES / CCI 分量，供 P3/P4 组合回测。
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "sec_concept"
UA = "CrossCycleResearch/2.0 (academic research; contact: research@example.com)"

# 覆盖 Ken French 10 行业的代表性美股（按 SIC 自动归类，不预设行业）
UNIVERSE = [
    # 消费非耐用品 / 食品饮料烟草
    "PG", "KO", "PEP", "MDLZ", "KMB", "CL", "GIS", "HSY", "STZ", "PM", "MO", "CEL", "KDP", "HRL", "SJM",
    # 消费耐用品 / 汽车 / 服饰 / 家具
    "F", "GM", "TSLA", "NKE", "LEG", "WHR", "HAS", "MAT", "GPC", "AZO", "ORLY", "LEVI", "VFC", "COL",
    # 制造业 / 机械 / 军工 / 工业
    "CAT", "DE", "GE", "HON", "BA", "LMT", "RTX", "NOC", "MM", "PH", "ETN", "EMR", "ITW", "DOV", "SWK", "GD", "HII",
    # 能源
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO", "OXY", "HAL", "DVN", "FANG", "PSX", "BKR",
    # 商业设备 / 科技
    "AAPL", "MSFT", "NVDA", "INTC", "AMD", "QCOM", "AVGO", "MU", "AMAT", "LRCX", "ORCL", "CRM",
    "ADBE", "IBM", "CSCO", "NOW", "PANW", "KLAC", "TXN", "SNPS", "CDNS", "INTU", "ADI", "SWKS",
    # 电信 / 传媒传输
    "T", "VZ", "TMUS", "CHTR", "CMCSA", "LUMN", "ATNI", "CABO", "SIRI",
    # 批发零售 / 餐饮
    "WMT", "COST", "HD", "LOW", "MCD", "SBUX", "TJX", "ROST", "AMZN", "TGT", "DG", "DLTR", "KR", "BBY", "YUM", "CMG",
    # 医疗健康
    "UNH", "JNJ", "PFE", "LLY", "MRK", "ABBV", "ABT", "TMO", "AMGN", "GILD", "BMY", "CVS", "CI", "ISRG", "MDT", "DHR",
    # 公用事业
    "NEE", "DUK", "SO", "AEP", "D", "EXC", "XEL", "SRE", "PEG", "ED", "WEC", "ETR", "AEE",
    # 金融 / 运输 / 其他
    "JPM", "BAC", "GS", "MS", "C", "WFC", "BLK", "SCHW", "AXP", "V", "MA", "SPGI",
    "DIS", "MAR", "HLT", "UNP", "UPS", "DAL", "UAL", "CCL", "RCL",
]

REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
            "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"]
CAPEX_TAGS = ["PaymentsToAcquirePropertyPlantAndEquipment", "CapitalExpenditures",
              "PaymentsToAcquireProductiveAssets"]
TAGS = {
    "rev": REV_TAGS,
    "gp": ["GrossProfit"],
    "capex": CAPEX_TAGS,
    "op": ["OperatingIncomeLoss"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity"],
}

_LOCK = {"last": 0.0}


def _get(url: str, retries: int = 2) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    for i in range(retries):
        # 全局限速 <= 8 req/s，符合 SEC 政策
        dt = time.time() - _LOCK["last"]
        if dt < 0.12:
            time.sleep(0.12 - dt)
        _LOCK["last"] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise  # tag 不存在属常态，立即换下一个 tag，不做退避重试
            if i == retries - 1:
                raise
            time.sleep(0.5)
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(0.8)
    raise RuntimeError("unreachable")


def load_sic10_ranges() -> list[tuple[str, int, int]]:
    """解析 Ken French 官方 Siccodes10.txt -> [(行业代码, lo, hi), ...]，Other 兜底。"""
    text = (ROOT / "data" / "Siccodes10.txt").read_text(encoding="latin-1")
    ranges = []
    cur = None
    for line in text.splitlines():
        m = re.match(r"^\s*\d+\s+([A-Za-z]+)\s+", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"^\s*(\d{4})\s*-\s*(\d{4})", line)
        if m and cur:
            ranges.append((cur, int(m.group(1)), int(m.group(2))))
    return ranges


SIC10_RANGES = load_sic10_ranges()


def sic_to_industry(sic: int | str | None) -> str:
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return "Other"
    for name, lo, hi in SIC10_RANGES:
        if lo <= s <= hi:
            return name
    return "Other"


def _annual_rows(units: list[dict], instantaneous: bool = False) -> list[dict]:
    """只保留年度流量（330-380 天）或资产负债表瞬时值（无 start / <100 天）。"""
    out = []
    for u in units:
        if u.get("val") is None or "end" not in u or "filed" not in u:
            continue
        days = (pd.Timestamp(u["end"]) - pd.Timestamp(u["start"])).days if "start" in u else 0
        if instantaneous:
            if days > 100:
                continue
        else:
            if not (330 <= days <= 380):
                continue
        out.append({"end": u["end"], "filed": u["filed"], "val": float(u["val"])})
    return out


def fetch_ticker_concept(ticker: str, ticker_map: dict[str, str], force: bool = False) -> dict | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{ticker}.json"
    if p.exists() and not force:
        return json.loads(p.read_text())
    cik = ticker_map.get(ticker)
    if not cik:
        return None
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    rec = {
        "ticker": ticker, "cik": cik, "name": sub.get("name"),
        "sic": sub.get("sic"), "sicDescription": sub.get("sicDescription"),
        "industry": sic_to_industry(sub.get("sic")), "facts": {},
    }
    for key, tags in TAGS.items():
        rows = []
        for tag in tags:
            try:
                obj = _get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{tag}.json")
                for unit, items in obj.get("units", {}).items():
                    if unit == "USD":
                        rows.extend(_annual_rows(items, instantaneous=(key in {"assets", "equity"})))
                if rows:
                    break
            except Exception:  # noqa: BLE001
                continue
        rec["facts"][key] = rows
    if not rec["facts"].get("rev"):
        return None
    p.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    return rec


def fetch_universe(force: bool = False) -> pd.DataFrame:
    """并发拉取全部 universe 的精简 PIT 基本面，返回元数据表。"""
    from src.data.sec_edgar import load_tickers
    tk = load_tickers().set_index("ticker")["cik"].to_dict()
    meta = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_ticker_concept, t, tk, force): t for t in UNIVERSE}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                r = fut.result()
                if r:
                    meta.append({k: r[k] for k in ("ticker", "cik", "name", "sic", "sicDescription", "industry")})
            except Exception as e:  # noqa: BLE001
                print(f"skip {t}: {e}", flush=True)
    df = pd.DataFrame(meta).sort_values(["industry", "ticker"]).reset_index(drop=True)
    (ROOT / "results" / "sec_industry_universe.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    return df


def _pit_latest(rows: list[dict], asof: str) -> dict | None:
    cand = [r for r in rows if r["filed"] <= asof]
    if not cand:
        return None
    cand.sort(key=lambda x: (x["end"], x["filed"]))
    return cand[-1]


def build_company_panel(asof_dates: list[str]) -> pd.DataFrame:
    rows = []
    for p in sorted(CACHE.glob("*.json")):
        rec = json.loads(p.read_text())
        for asof in asof_dates:
            snap = {"ticker": rec["ticker"], "industry": rec["industry"], "asof": asof}
            vals = {}
            for key, rws in rec["facts"].items():
                latest = _pit_latest(rws, asof)
                snap[f"{key}_filed"] = latest["filed"] if latest else None
                snap[f"{key}_end"] = latest["end"] if latest else None
                vals[key] = latest["val"] if latest else np.nan
            snap.update(vals)
            # 营收 YoY、毛利率变化、资本纪律（用同一报告期对齐）
            if vals.get("rev") and vals.get("gp") is not None and vals["rev"] > 0:
                snap["gross_margin"] = vals["gp"] / vals["rev"]
            if vals.get("rev") and vals.get("capex") is not None and vals["rev"] > 0:
                snap["capex_to_rev"] = vals["capex"] / vals["rev"]
            if vals.get("op") is not None and vals.get("rev") and vals["rev"] > 0:
                snap["op_margin"] = vals["op"] / vals["rev"]
            if vals.get("ni") is not None and vals.get("equity") and vals["equity"] > 0:
                snap["roe"] = vals["ni"] / vals["equity"]
            rows.append(snap)
    out = pd.DataFrame(rows).sort_values(["ticker", "asof"]).reset_index(drop=True)
    for col in ["rev", "capex", "gp", "op", "assets", "equity", "gross_margin", "capex_to_rev", "op_margin"]:
        out[f"{col}_yoy"] = out.groupby("ticker")[col].pct_change()
    out["gm_chg"] = out.groupby("ticker")["gross_margin"].diff()
    out["capex_to_rev_med"] = out.groupby("ticker")["capex_to_rev"].transform(
        lambda s: s.expanding(min_periods=3).median()
    )
    out["capex_disc"] = out["capex_to_rev"] - out["capex_to_rev_med"]
    return out


def build_industry_pes(asof_dates: list[str]) -> pd.DataFrame:
    """按行业聚合成 PES / CCI 分量（均为行业截面标准化前的原始量）。"""
    panel = build_company_panel(asof_dates)
    # 截尾极端值，避免单个公司重组污染行业
    for col in ["rev_yoy", "gm_chg", "capex_disc", "gross_margin_yoy", "capex_to_rev_yoy"]:
        if col in panel.columns:
            panel[col] = panel.groupby("asof")[col].transform(
                lambda s: s.clip(s.quantile(0.02), s.quantile(0.98))
            )
    g = panel.groupby(["asof", "industry"]).agg(
        n=("ticker", "size"),
        rev_accel=("rev_yoy", "median"),
        gm_mom=("gm_chg", "median"),
        capex_disc=("capex_disc", "median"),
        rev_yoy=("rev_yoy", "median"),
        dispersion=("rev_yoy", lambda s: s.std(ddof=1) / max(abs(s.median()), 1e-6)),
    ).reset_index()
    return g


if __name__ == "__main__":
    meta = fetch_universe()
    print("universe:", meta.shape)
    print(meta.groupby("industry").size().to_string())
