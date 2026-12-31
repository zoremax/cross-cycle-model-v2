"""SEC EDGAR XBRL companyfacts 适配器 —— 补齐 SPEC v1 的 P0 数据缺口。

优势：
  1. 免费、无需密钥、覆盖 10,000+ 美股
  2. 每个 XBRL fact 带 `filed`（实际报送日）与 `accn`，可构造严格 Point-in-Time 面板，
     彻底消除 SPEC v1 中 `publish_date_estimated=1` 占 100% 的前视偏差
  3. 提供 Revenues / Capex / GrossProfit / Assets / Equity 等，支持 L1 与 L2 回测

合规：SEC 要求 User-Agent 含可识别的主体与联系方式，并限制 <=10 req/s。
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "sec"
UA = "CrossCycleResearch/2.0 (academic research; contact: research@example.com)"

REV_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
CAPEX_TAGS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "CapitalExpenditures",
    "PaymentsToAcquireProductiveAssets",
]
GP_TAGS = ["GrossProfit"]
OP_TAGS = ["OperatingIncomeLoss"]
NI_TAGS = ["NetIncomeLoss"]
ASSET_TAGS = ["Assets"]
EQ_TAGS = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
DA_TAGS = ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet"]


def _get(url: str, retries: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))
    raise RuntimeError("unreachable")


def load_tickers() -> pd.DataFrame:
    p = CACHE / "company_tickers.json"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(_get("https://www.sec.gov/files/company_tickers.json"))
    d = json.loads(p.read_text())
    df = pd.DataFrame(d.values())
    df["cik"] = df["cik_str"].astype(int).map(lambda x: f"{x:010d}")
    return df[["cik", "ticker", "title"]].sort_values("ticker").reset_index(drop=True)


def fetch_companyfacts(cik: str, throttle: float = 0.15) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"CIK{cik}.json"
    if p.exists():
        return json.loads(p.read_text())
    data = json.loads(_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"))
    p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    time.sleep(throttle)
    return data


def _best_tag(facts: dict, tags: list[str], tag_type: str = "USD") -> list[dict]:
    """合并所有候选 XBRL tag 的历史观测（公司常在不同年份更换 tag）。"""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    merged: list[dict] = []
    for t in tags:
        if t in gaap and tag_type in gaap[t].get("units", {}):
            merged.extend(gaap[t]["units"][tag_type])
    return merged


def _pit_latest(units: list[dict], asof: str, annual_only: bool = True) -> dict | None:
    """取 filed <= asof 的、duration 最长的年度/TTM 观测；同一报告期取最新 filed。"""
    cand = []
    for u in units:
        if u.get("filed", "9999") > asof or "end" not in u:
            continue
        if annual_only:
            if "start" not in u:
                continue
            days = (pd.Timestamp(u["end"]) - pd.Timestamp(u["start"])).days
            if not (330 <= days <= 380):
                continue
        else:
            days = (pd.Timestamp(u["end"]) - pd.Timestamp(u["start"])).days if "start" in u else 0
            if days > 100:  # 资产负债表的瞬时值，排除流量口径
                continue
        cand.append((u["end"], u["filed"], days, float(u["val"])))
    if not cand:
        return None
    # 优先最近报告期结束日，其次最近报送日
    cand.sort(key=lambda x: (x[0], x[1]))
    end, filed, days, val = cand[-1]
    return {"end": end, "filed": filed, "days": days, "val": val}


def pit_fundamentals(facts: dict, asof: str) -> dict:
    """严格 PIT 基本面快照：只用 asof 当日已报送的 10-K/10-Q 数据。"""
    out = {"asof": asof, "entity": facts.get("entityName", "")}
    mapping = {
        "rev": REV_TAGS, "capex": CAPEX_TAGS, "gp": GP_TAGS, "op": OP_TAGS,
        "ni": NI_TAGS, "assets": ASSET_TAGS, "equity": EQ_TAGS, "da": DA_TAGS,
    }
    for key, tags in mapping.items():
        annual_only = key not in {"assets", "equity"}
        rec = _pit_latest(_best_tag(facts, tags), asof, annual_only=annual_only)
        out[key] = rec["val"] if rec else None
        out[f"{key}_filed"] = rec["filed"] if rec else None
        out[f"{key}_end"] = rec["end"] if rec else None
    # 派生指标
    if out.get("rev") and out["rev"] > 0:
        out["capex_to_rev"] = out["capex"] / out["rev"] if out.get("capex") is not None else None
        out["gross_margin"] = out["gp"] / out["rev"] if out.get("gp") is not None else None
        out["op_margin"] = out["op"] / out["rev"] if out.get("op") is not None else None
    if out.get("equity") and out["equity"] > 0 and out.get("ni") is not None:
        out["roe"] = out["ni"] / out["equity"]
    return out


def build_panel(tickers: list[str], asof_dates: list[str], throttle: float = 0.15) -> pd.DataFrame:
    """批量构建 (ticker, asof) 的 PIT 基本面面板。"""
    tk = load_tickers().set_index("ticker")
    rows = []
    for t in tickers:
        if t not in tk.index:
            continue
        cik = tk.loc[t, "cik"]
        try:
            facts = fetch_companyfacts(cik, throttle=throttle)
        except Exception as e:  # noqa: BLE001
            print(f"skip {t}: {e}", flush=True)
            continue
        for asof in asof_dates:
            rec = pit_fundamentals(facts, asof)
            rec["ticker"] = t
            rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tk = load_tickers()
    print("tickers:", len(tk), tk.head(3).to_string(index=False))
    f = fetch_companyfacts("0000320193")
    for d in ["2020-01-01", "2023-01-01", "2026-01-01"]:
        r = pit_fundamentals(f, d)
        print(d, "rev=", r["rev"], "capex=", r["capex"], "gm=", r.get("gross_margin"),
              "roe=", r.get("roe"), "filed=", r["rev_filed"])
