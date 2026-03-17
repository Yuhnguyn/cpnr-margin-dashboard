"""Định nghĩa cấu trúc dữ liệu cho kết quả mô phỏng CPNR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskResult:
    ticker: str
    grade: str
    p_call: float
    cpnr: float
    mean_return: float
    std_return: float
