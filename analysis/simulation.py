"""Mô phỏng xác suất margin call và CPNR bằng Monte Carlo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

import numpy as np

from .markov_model import STATE_VALUES, STATE_TO_INDEX
from .preprocessing import ReturnSeries


logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    p_call: float
    cpnr: float
    mean_return: float
    std_return: float


@dataclass
class SimulationPaths:
    cum_returns: np.ndarray  # shape (n_sim, horizon)
    final_returns: np.ndarray
    mean_return: float
    std_return: float


def _build_state_return_map(series: ReturnSeries) -> Dict[int, np.ndarray]:
    state_returns: Dict[int, np.ndarray] = {}
    for state in STATE_VALUES:
        mask = series.states == state
        if mask.any():
            state_returns[state] = np.sort(series.simple_returns.loc[mask].to_numpy())
    if not state_returns:
        logger.warning("Không có dữ liệu return phân loại theo trạng thái")
    return state_returns


def _sample_from_distribution(values: np.ndarray, rng: np.random.Generator) -> float:
    """Lấy mẫu theo phân vị để giữ lại các đuôi phân phối."""

    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    u = rng.random()
    pos = u * (values.size - 1)
    lower = int(np.floor(pos))
    upper = min(lower + 1, values.size - 1)
    weight = pos - lower
    return float(values[lower] * (1 - weight) + values[upper] * weight)


def simulate_cpnr(
    transition_matrix: np.ndarray,
    series: ReturnSeries,
    initial_state: int,
    n_sim: int = 1000,
    horizon: int = 60,
    loss_threshold: float = -0.15,
    random_seed: int | None = 42,
) -> SimulationResult:
    """Chạy mô phỏng Monte Carlo để tính P(C) và CPNR."""

    rng = np.random.default_rng(random_seed)
    state_returns = _build_state_return_map(series)
    fallback = np.sort(series.simple_returns.to_numpy())
    if fallback.size == 0:
        fallback = np.array([0.0])
    
    call_count = 0
    loss_given_call = 0
    final_returns = np.empty(n_sim, dtype=float)

    for i in range(n_sim):
        state = initial_state if initial_state in STATE_TO_INDEX else 0
        cum = 1.0
        margin_called = False
        call_cum = None

        for _ in range(horizon):
            returns_pool = state_returns.get(state, fallback)
            ret = _sample_from_distribution(returns_pool, rng)
            cum *= 1 + ret
            if not margin_called and cum - 1 <= loss_threshold:
                margin_called = True
                call_cum = cum  # giá trị danh mục ngay tại thời điểm bị call

            probs = transition_matrix[STATE_TO_INDEX.get(state, 1)]
            state = int(rng.choice(STATE_VALUES, p=probs))

        final_ret = cum - 1
        final_returns[i] = final_ret
        if margin_called:
            call_count += 1
            # so sánh với giá trị tại thời điểm call để kiểm tra có tiếp tục lỗ
            if cum < (call_cum if call_cum is not None else 1.0):
                loss_given_call += 1

    p_call = call_count / n_sim if n_sim else 0.0
    cpnr = loss_given_call / call_count if call_count else 0.0
    return SimulationResult(
        p_call=p_call,
        cpnr=cpnr,
        mean_return=float(final_returns.mean()),
        std_return=float(final_returns.std(ddof=0)),
    )


def simulate_price_paths(
    transition_matrix: np.ndarray,
    series: ReturnSeries,
    initial_state: int,
    n_sim: int = 1000,
    horizon: int = 60,
    random_seed: int | None = 42,
) -> SimulationPaths:
    """Mô phỏng đường đi giá để phân tích hành vi danh mục."""

    rng = np.random.default_rng(random_seed)
    state_returns = _build_state_return_map(series)
    fallback = np.sort(series.simple_returns.to_numpy())
    if fallback.size == 0:
        fallback = np.array([0.0])

    cum_paths = np.ones((n_sim, horizon), dtype=float)
    final_returns = np.empty(n_sim, dtype=float)

    for sim_idx in range(n_sim):
        state = initial_state if initial_state in STATE_TO_INDEX else 0
        cum = 1.0

        for step in range(horizon):
            returns_pool = state_returns.get(state, fallback)
            ret = _sample_from_distribution(returns_pool, rng)
            cum *= 1 + ret
            cum_paths[sim_idx, step] = cum

            probs = transition_matrix[STATE_TO_INDEX.get(state, 1)]
            state = int(rng.choice(STATE_VALUES, p=probs))

        final_returns[sim_idx] = cum - 1

    mean_return = float(final_returns.mean()) if n_sim else 0.0
    std_return = float(final_returns.std(ddof=0)) if n_sim else 0.0
    return SimulationPaths(
        cum_returns=cum_paths,
        final_returns=final_returns,
        mean_return=mean_return,
        std_return=std_return,
    )
