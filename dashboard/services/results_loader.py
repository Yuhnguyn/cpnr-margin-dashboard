"""Utilities for loading and enriching CPNR simulation outputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from dashboard import settings


GRADE_ORDER = ["A", "B", "C", "D", "E", "F"]


class ResultsLoadError(RuntimeError):
    """Raised when the dashboard cannot load or parse the results file."""


@dataclass
class ResultsBundle:
    data: pd.DataFrame
    source_path: Path
    last_modified: Optional[datetime]


def _compute_sharpe_proxy(row: pd.Series) -> float:
    std = row.get("std_return")
    mean = row.get("mean_return")
    if std is None or std == 0:
        return float("nan")
    return float(mean / std)


def _infer_last_modified(path: Path) -> Optional[datetime]:
    try:
        stat_result = path.stat()
    except FileNotFoundError:
        return None
    return datetime.fromtimestamp(stat_result.st_mtime)


def load_results(csv_path: Path | None = None) -> ResultsBundle:
    """Load the simulation results CSV, enrich basic fields and return a bundle."""

    path = Path(csv_path) if csv_path is not None else settings.RESULTS_CSV_PATH
    if not path.exists():
        raise ResultsLoadError(f"Không tìm thấy file kết quả tại: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - fallback for unexpected IO issues
        raise ResultsLoadError(f"Lỗi đọc file kết quả: {exc}") from exc

    if df.empty:
        raise ResultsLoadError("File kết quả rỗng, không có dữ liệu để hiển thị")

    expected_cols = {"ticker", "grade", "p_call", "cpnr", "mean_return", "std_return"}
    missing = expected_cols.difference(df.columns)
    if missing:
        raise ResultsLoadError(f"Thiếu các cột bắt buộc trong file kết quả: {', '.join(sorted(missing))}")

    # Normalize ticker codes and grade for consistent display.
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["grade"] = df["grade"].astype(str).str.upper()
    extra_grades = [grade for grade in sorted(df["grade"].unique()) if grade not in GRADE_ORDER]
    grade_categories = GRADE_ORDER + extra_grades
    df["grade"] = pd.Categorical(df["grade"], categories=grade_categories, ordered=True)

    # Additional helper columns for the dashboard.
    df["p_call_pct"] = df["p_call"] * 100
    df["cpnr_pct"] = df["cpnr"] * 100
    df["mean_return_pct"] = df["mean_return"] * 100
    df["std_return_pct"] = df["std_return"] * 100
    df["sharpe_proxy"] = df.apply(_compute_sharpe_proxy, axis=1)
    df["risk_flag"] = np.where(
        (df["p_call"] >= settings.PCALL_ALERT_THRESHOLD) | (df["cpnr"] >= settings.CPNR_ALERT_THRESHOLD),
        True,
        False,
    )

    # Sort by the highest risk signal by default.
    df.sort_values(["p_call", "cpnr", "mean_return"], ascending=[False, False, True], inplace=True)
    df.reset_index(drop=True, inplace=True)

    return ResultsBundle(
        data=df,
        source_path=path,
        last_modified=_infer_last_modified(path),
    )
