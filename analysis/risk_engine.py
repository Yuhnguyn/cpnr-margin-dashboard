"""Tiện ích mô phỏng phục vụ pipeline CPNR đơn giản."""

from __future__ import annotations

import logging

from .markov_model import build_transition_matrix, choose_initial_state
from .metrics_config import MetricsConfig
from .preprocessing import ReturnSeries
from .simulation import SimulationPaths, SimulationResult, simulate_cpnr, simulate_price_paths


logger = logging.getLogger(__name__)


def _prepare_markov_inputs(return_series: ReturnSeries) -> tuple:
    """Trả về ma trận chuyển trạng thái và trạng thái khởi đầu."""

    matrix = build_transition_matrix(return_series.states)
    initial_state = choose_initial_state(return_series.states)
    return matrix, initial_state


def generate_paths(
    return_series: ReturnSeries,
    ticker: str,
    grade: str,
    *,
    config: MetricsConfig,
) -> SimulationPaths:
    """Sinh đường giá mô phỏng cho một mã cổ phiếu."""

    matrix, initial_state = _prepare_markov_inputs(return_series)
    paths = simulate_price_paths(
        transition_matrix=matrix,
        series=return_series,
        initial_state=initial_state,
        n_sim=config.n_sim,
        horizon=config.horizon,
        random_seed=config.random_seed,
    )
    logger.debug("Đã mô phỏng %s đường giá cho %s (grade %s)", config.n_sim, ticker, grade or "N/A")
    return paths


def compute_simple_cpnr(
    return_series: ReturnSeries,
    ticker: str,
    grade: str,
    *,
    config: MetricsConfig,
) -> SimulationResult:
    """Tính P(call) và CPNR dạng simple, không phụ thuộc tham số margin."""

    matrix, initial_state = _prepare_markov_inputs(return_series)
    result = simulate_cpnr(
        transition_matrix=matrix,
        series=return_series,
        initial_state=initial_state,
        n_sim=config.n_sim,
        horizon=config.horizon,
        loss_threshold=config.simple_loss_threshold,
        random_seed=config.random_seed,
    )
    logger.debug(
        "Simple CPNR %s: p_call=%.4f, cpnr=%.4f (grade %s)",
        ticker,
        result.p_call,
        result.cpnr,
        grade or "N/A",
    )
    return result
