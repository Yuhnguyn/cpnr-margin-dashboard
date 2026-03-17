"""Tiền xử lý dữ liệu giá trước khi xây dựng mô hình Markov."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


@dataclass
class ReturnSeries:
    dates: pd.DatetimeIndex
    prices: pd.Series
    simple_returns: pd.Series
    log_returns: pd.Series
    states: pd.Series


def preprocess_price_series(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Chuẩn hóa chuỗi giá cho từng ticker."""

    df = prices[prices["Ticker"] == ticker].copy()
    if df.empty:
        raise ValueError(f"Không có dữ liệu giá cho {ticker}")

    df = df.drop_duplicates(subset="date", keep="last")
    df = df.set_index("date").sort_index()

    full_range = pd.bdate_range(df.index.min(), df.index.max())
    aligned = df.reindex(full_range)
    missing_ratio = aligned["close"].isna().mean()
    if missing_ratio > 0.2:
        logger.warning("%s thiếu %.1f%% dữ liệu giá", ticker, missing_ratio * 100)

    aligned["close"] = aligned["close"].ffill().bfill()
    aligned = aligned.dropna(subset=["close"])
    aligned["Ticker"] = ticker
    return aligned.reset_index(names="date")


def compute_returns(clean_prices: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Tính simple return và log return."""

    prices = clean_prices.set_index("date")["close"].sort_index()
    simple_ret = prices.pct_change().dropna()
    log_ret = np.log1p(simple_ret)
    return simple_ret, log_ret




def classify_states(log_returns: pd.Series, base_threshold: float = 0.005) -> pd.Series:
    """Phân loại trạng thái giá dựa trên độ lớn log-return."""

    if log_returns.empty:
        return pd.Series(dtype=int)

    dynamic_thr = log_returns.abs().quantile(0.67)
    threshold = float(max(base_threshold, dynamic_thr))

    states = (
        log_returns.apply(
            lambda x: -1 if x <= -threshold else (1 if x >= threshold else 0)
        ).astype(int)
    )
    return states


def build_return_series(prices: pd.DataFrame, ticker: str) -> ReturnSeries:
    """Gom toàn bộ bước tiền xử lý cho một ticker."""

    clean_prices = preprocess_price_series(prices, ticker)
    simple_ret, log_ret = compute_returns(clean_prices)
    # Giữ nguyên chuỗi lợi nhuận để bảo toàn các cú tăng/giảm mạnh cho bước mô phỏng
    states = classify_states(log_ret)
    common_idx = simple_ret.index.intersection(states.index)
    simple_ret = simple_ret.loc[common_idx]
    log_ret = log_ret.loc[common_idx]
    states = states.loc[common_idx]
    price_series = clean_prices.set_index("date")["close"].loc[common_idx]
    return ReturnSeries(
        dates=common_idx,
        prices=price_series,
        simple_returns=simple_ret,
        log_returns=log_ret,
        states=states,
    )
