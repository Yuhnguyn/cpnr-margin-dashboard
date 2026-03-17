"""Các hàm đọc dữ liệu đầu vào cho mô hình CPNR."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


def load_adjusted_ranks(path: str | Path) -> pd.DataFrame:
    """Đọc danh sách công ty và grade từ file adjust_rank."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file adjust_rank: {file_path}")

    df = pd.read_csv(file_path)
    required_cols = {"Ticker"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"File adjust_rank thiếu cột: {missing}")

    df = df.copy()
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    if "grade_adj" in df.columns:
        df["grade_adj"] = df["grade_adj"].astype(str).str.upper().str.strip()
    elif "Grade" in df.columns:
        df["grade_adj"] = df["Grade"].astype(str).str.upper().str.strip()
    elif "grade" in df.columns:
        df["grade_adj"] = df["grade"].astype(str).str.upper().str.strip()
    else:
        raise ValueError("Không tìm thấy cột grade/grade_adj trong adjust_rank.")
    logger.info("Đã tải %s ticker từ %s", df.shape[0], file_path)
    return df


def load_price_history(path: str | Path) -> pd.DataFrame:
    """Đọc dữ liệu giá đã crawl (CSV)."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file giá: {file_path}")

    df = pd.read_csv(file_path)
    required_cols = {"time", "close", "ticker"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"File giá thiếu cột: {missing}")

    df = df.copy()
    df.rename(columns={"time": "date", "ticker": "Ticker"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["Ticker", "date"])  # giữ thứ tự đúng
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    logger.info(
        "Đã tải %s dòng giá, %s mã từ %s",
        df.shape[0],
        df["Ticker"].nunique(),
        file_path,
    )
    return df
