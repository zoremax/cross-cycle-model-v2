"""下载并缓存全部公开数据源（免密钥，使用 curl 以适配 FRED/Ken French 的连接策略）。

运行：python3.11 scripts/fetch_all.py
- FRED CSV：26 条核心宏观序列（1990 起，串行低速）
- Yahoo Finance chart API：四国 ETF + 行业 ETF 月度价格
- World Bank API：US/CN/JP/HK 年度 GDP/CPI
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FRED_DIR = DATA / "fred"
PRICE_DIR = DATA / "prices"

FRED_SERIES = {
    "GDPC1": "实际GDP(季度,年化)", "INDPRO": "工业生产指数", "MANEMP": "制造业就业",
    "CUMFNS": "制造业产能利用率", "CPIAUCSL": "CPI(季调)", "CPILFESL": "核心CPI(季调)",
    "DFF": "联邦基金利率", "GS10": "10年期美债收益率", "GS2": "2年期美债收益率",
    "T10Y2Y": "10Y-2Y期限利差", "BAMLH0A0HYM2": "高收益债OAS", "VIXCLS": "VIX",
    "UMCSENT": "密歇根消费者信心", "HOUST": "新屋开工", "PERMIT": "建筑许可",
    "UNRATE": "失业率", "ICSA": "初请失业金", "DTWEXBGS": "美元广义贸易加权指数",
    "SP500": "标普500指数", "BAA10Y": "Baa企业债利差", "PCEPI": "PCE物价指数",
    "M2SL": "M2货币供应", "WALCL": "美联储资产负债表", "T10YIE": "10年盈亏平衡通胀",
    "ISRATIO": "库存销售比", "PAYEMS": "非农就业",
}

TICKERS = ["SPY", "FXI", "EWJ", "EWH", "EWY", "QQQ", "TLT", "GLD", "HYG", "IWM",
           "XLK", "XLE", "XLF", "XLI", "XLV"]


def curl(url: str, out: Path, timeout: int = 25) -> bool:
    cmd = ["curl", "-sSL", "-m", str(timeout), "-H", "User-Agent: Mozilla/5.0 (compatible; CrossCycleResearch/2.0)",
           "-o", str(out), "-w", "%{http_code}", url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() == "200" and out.exists() and out.stat().st_size > 100


def download_fred(force: bool = False) -> None:
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    for sid, desc in FRED_SERIES.items():
        out = FRED_DIR / f"{sid}.csv"
        if out.exists() and not force:
            continue
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1990-01-01"
        ok = curl(url, out)
        print(f"FRED {sid:16s} {'OK' if ok else 'FAIL'} {out.stat().st_size if out.exists() else 0}", flush=True)
        time.sleep(0.2)
    (FRED_DIR / "meta.json").write_text(json.dumps(FRED_SERIES, ensure_ascii=False, indent=2))


def download_yahoo() -> None:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    p1, p2 = 631152000, 1798675200  # 1990-01-01 ~ 2026-12-31
    for tk in TICKERS:
        out = PRICE_DIR / f"{tk}.csv"
        if out.exists() and out.stat().st_size > 100:
            continue
        tmp = PRICE_DIR / f"_{tk}.json"
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?period1={p1}&period2={p2}&interval=1mo"
        if not curl(url, tmp):
            print(f"YAHOO {tk} download failed", flush=True)
            continue
        try:
            obj = json.loads(tmp.read_text())
            res = obj["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
            df = pd.DataFrame({
                "date": pd.to_datetime(ts, unit="s"),
                "open": q["open"], "high": q["high"], "low": q["low"],
                "close": q["close"], "adj_close": adj, "volume": q["volume"],
            })
            df.to_csv(out, index=False)
            print(f"YAHOO {tk:6s} {len(df):5d} rows", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"YAHOO {tk} parse failed: {e}", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
        time.sleep(0.15)


def download_worldbank() -> None:
    out = DATA / "worldbank_gdp_growth.csv"
    if out.exists():
        return
    url = ("https://api.worldbank.org/v2/country/US;CN;JP;HK/indicator/NY.GDP.MKTP.KD.ZG"
           "?format=json&per_page=300&date=1990:2025")
    tmp = DATA / "_wb.json"
    if curl(url, tmp):
        obj = json.loads(tmp.read_text())
        rows = [{"country": r["country"]["id"], "year": int(r["date"]), "value": r["value"]}
                for r in obj[1] if r["value"] is not None]
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"WORLDBANK {len(rows)} rows")
    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    download_fred(force=True)
    download_yahoo()
    download_worldbank()
