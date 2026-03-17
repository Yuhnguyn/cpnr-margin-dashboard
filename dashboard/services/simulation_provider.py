"""Helpers to compute simulation summaries for dashboard visualisations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd

from dashboard import settings

# Lazy imports of the heavy analysis modules to avoid slowing startup.
from analysis.data_io import load_price_history
from analysis.metrics_config import MetricsConfig
from analysis.preprocessing import ReturnSeries, build_return_series
from analysis.risk_engine import generate_paths


class SimulationLoadError(RuntimeError):
    """Raised when the dashboard fails to generate simulation paths."""


@dataclass(frozen=True)
class SimulationSummary:
    ticker: str
    grade: str | None
    horizon: int
    n_sim: int
    percentiles: pd.DataFrame  # columns: day, pXX..., mean


def _build_config() -> MetricsConfig:
    return MetricsConfig(**settings.SIM_CONFIG)


@lru_cache(maxsize=1)
def _load_prices() -> pd.DataFrame:
    try:
        return load_price_history(settings.PRICE_HISTORY_PATH)
    except Exception as exc:  # pragma: no cover - IO errors are surfaced to UI
        raise SimulationLoadError(f"Không thể tải dữ liệu giá: {exc}") from exc


def _make_percentile_dataframe(
    *,
    horizon: int,
    percentiles: Iterable[int],
    cum_returns: np.ndarray,
) -> pd.DataFrame:
    perc_values = np.percentile(cum_returns, percentiles, axis=0)
    summary = pd.DataFrame({"day": np.arange(1, horizon + 1, dtype=int)})
    for idx, level in enumerate(percentiles):
        summary[f"p{int(level):02d}"] = perc_values[idx]
    summary["mean"] = cum_returns.mean(axis=0)

    # prepend day 0 baseline = 1.0 for smoother chart anchoring
    initial_row = {"day": 0}
    initial_row.update({col: 1.0 for col in summary.columns if col != "day"})
    summary = pd.concat([pd.DataFrame([initial_row]), summary], ignore_index=True)
    return summary


@lru_cache(maxsize=64)
def get_simulation_summary(ticker: str, grade: str | None) -> SimulationSummary:
    prices = _load_prices()
    try:
        series: ReturnSeries = build_return_series(prices, ticker)
    except Exception as exc:
        raise SimulationLoadError(f"Không thể chuẩn bị chuỗi giá cho {ticker}: {exc}") from exc

    config = _build_config()
    try:
        paths = generate_paths(series, ticker=ticker, grade=grade or "", config=config)
    except Exception as exc:
        raise SimulationLoadError(f"Lỗi mô phỏng đường giá cho {ticker}: {exc}") from exc

    summary_df = _make_percentile_dataframe(
        horizon=config.horizon,
        percentiles=settings.SIM_PERCENTILES,
        cum_returns=paths.cum_returns,
    )
    return SimulationSummary(
        ticker=ticker,
        grade=grade,
        horizon=config.horizon,
        n_sim=int(paths.cum_returns.shape[0]),
        percentiles=summary_df,
    )
