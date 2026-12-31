"""Ken French Data Library 解析器。

数据源：https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
免费、无需密钥、月度更新，包含 49/10/5 行业组合、FF5 因子、投资排序组合。
本模块只解析「月度」区块，自动跳过年度区块与版权尾注。
"""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _read_monthly_block(path: Path, marker: str = "Monthly") -> pd.DataFrame:
    lines = path.read_text(encoding="latin-1").splitlines()
    start = None
    for idx, line in enumerate(lines):
        if marker in line and ("Return" in line or "returns" in line):
            start = idx + 1
            break
    if start is None:
        # 无显式区块标记的文件（如 F-F_Research_Data_Factors.csv）：定位首个 6 位数字数据行
        for idx, line in enumerate(lines):
            if re.match(r"^\s*\d{6}\s*,", line):
                # 向上找最近的表头行
                for j in range(idx - 1, -1, -1):
                    if "," in lines[j] and not re.match(r"^\s*\d{6}\s*,", lines[j]):
                        start = j
                        break
                break
    if start is None:
        raise ValueError(f"未找到月度区块标记: {path}")

    header = [c.strip() for c in lines[start].split(",")]
    rows = []
    for line in lines[start + 1:]:
        s = line.strip()
        if not s:
            break
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 2:
            break
        ym = parts[0]
        if not re.fullmatch(r"\d{6}", ym):
            break
        vals = []
        for p in parts[1:]:
            try:
                v = float(p)
                vals.append(v / 100.0 if abs(v) < 999 else float("nan"))
            except ValueError:
                vals.append(float("nan"))
        rows.append([ym] + vals)
    df = pd.DataFrame(rows, columns=["ym"] + header[1:])
    df["date"] = pd.to_datetime(df["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
    return df.set_index("date").drop(columns=["ym"])


def load_industry_49(n: int = 49, value_weighted: bool = True) -> pd.DataFrame:
    """49/30/... 行业组合月度收益。n 支持 5/10/12/17/30/38/48/49。"""
    fname = DATA_DIR / f"{n}_Industry_Portfolios.csv"
    if not fname.exists():
        raise FileNotFoundError(f"请先下载 {fname.name}")
    return _read_monthly_block(fname)


def load_investment_sorts() -> pd.DataFrame:
    """按资产增长率排序的投资组合（Lo 30 / Med 40 / Hi 30 等）。"""
    return _read_monthly_block(DATA_DIR / "Portfolios_Formed_on_INV.csv")


def load_ff_factors() -> pd.DataFrame:
    """Fama-French 3 因子月度数据（含 Mkt-RF, SMB, HML, RF）。"""
    return _read_monthly_block(DATA_DIR / "F-F_Research_Data_Factors.csv")


def load_ff5() -> pd.DataFrame:
    """Fama-French 5 因子月度数据（含 Mkt-RF, SMB, HML, RMW, CMA, RF）。"""
    p = DATA_DIR / "F-F_Research_Data_5_Factors_2x3.csv"
    return _read_monthly_block(p) if p.exists() else load_ff_factors()


if __name__ == "__main__":
    df = load_industry_49()
    print("49 行业组合:", df.shape, df.index.min(), df.index.max())
    print(df.columns.tolist())
    inv = load_investment_sorts()
    print("投资排序:", inv.shape, inv.columns.tolist())
    ff = load_ff_factors()
    print("FF 因子:", ff.shape, ff.columns.tolist())
