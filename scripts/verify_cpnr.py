"""Công cụ kiểm chứng chéo kết quả CPNR mô phỏng."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.data_io import load_price_history
from analysis.markov_model import (
    STATE_TO_INDEX,
    STATE_VALUES,
    build_transition_matrix,
    choose_initial_state,
)
from analysis.metrics_config import MetricsConfig
from analysis.preprocessing import ReturnSeries, build_return_series
from analysis.risk_engine import compute_simple_cpnr
from analysis.simulation import _build_state_return_map, _sample_from_distribution


logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def _simulate_bruteforce(
    *,
    matrix: np.ndarray,
    state_returns: Dict[int, np.ndarray],
    fallback: np.ndarray,
    initial_state: int,
    n_sim: int,
    horizon: int,
    threshold: float,
    random_seed: int | None,
) -> tuple[float, float]:
    """Lặp lại thuật toán simulate_cpnr để đối chiếu."""

    rng = np.random.default_rng(random_seed)
    call_count = 0
    loss_given_call = 0

    for sim_idx in range(n_sim):
        state = initial_state if initial_state in STATE_TO_INDEX else 0
        cum = 1.0
        margin_called = False
        call_cum = None

        for _step in range(horizon):
            returns_pool = state_returns.get(state, fallback)
            ret = _sample_from_distribution(returns_pool, rng)
            cum *= 1 + ret
            if not margin_called and cum - 1 <= threshold:
                margin_called = True
                call_cum = cum

            probs = matrix[STATE_TO_INDEX.get(state, 1)]
            state = int(rng.choice(STATE_VALUES, p=probs))

        final_ret = cum - 1
        if margin_called:
            call_count += 1
            if cum < (call_cum if call_cum is not None else 1.0):
                loss_given_call += 1

    p_call = call_count / n_sim if n_sim else 0.0
    cpnr = loss_given_call / call_count if call_count else 0.0
    return p_call, cpnr


def _historical_stats(
    series: ReturnSeries,
    *,
    threshold: float,
    horizon: int,
) -> tuple[float, float]:
    """Thống kê xác suất call và tỷ lệ lỗ khi call từ dữ liệu thực."""

    prices = series.prices.to_numpy()
    if prices.size < 2:
        return 0.0, 0.0

    rolling_max = np.maximum.accumulate(prices)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = np.divide(
            prices,
            rolling_max,
            out=np.ones_like(prices),
            where=rolling_max != 0,
        ) - 1.0

    call_indices = np.flatnonzero(drawdown <= threshold)
    if call_indices.size == 0:
        return 0.0, 0.0

    p_call_hist = call_indices.size / prices.size

    losses = 0
    for idx in call_indices:
        terminal_idx = min(idx + horizon - 1, prices.size - 1)
        if prices[terminal_idx] < prices[idx]:
            losses += 1

    cpnr_hist = losses / call_indices.size if call_indices.size else 0.0
    return float(p_call_hist), float(cpnr_hist)


def verify_cpnr(
    price_path: Path,
    ticker: str,
    *,
    config: MetricsConfig,
    verbose: bool = False,
) -> None:
    _setup_logging(verbose)

    logger.info("Đang tải dữ liệu giá từ %s", price_path)
    prices_df = load_price_history(price_path)
    series = build_return_series(prices_df, ticker)
    logger.info("Chuỗi dữ liệu %s có %s ngày", ticker, series.simple_returns.size)

    matrix = build_transition_matrix(series.states)
    initial_state = choose_initial_state(series.states)
    state_returns = _build_state_return_map(series)
    fallback = np.sort(series.simple_returns.to_numpy())
    if fallback.size == 0:
        fallback = np.array([0.0])

    brute_p_call, brute_cpnr = _simulate_bruteforce(
        matrix=matrix,
        state_returns=state_returns,
        fallback=fallback,
        initial_state=initial_state,
        n_sim=config.n_sim,
        horizon=config.horizon,
        threshold=config.simple_loss_threshold,
        random_seed=config.random_seed,
    )

    sim_metrics = compute_simple_cpnr(
        series,
        ticker=ticker,
        grade="",
        config=config,
    )

    hist_p_call, hist_cpnr = _historical_stats(
        series,
        threshold=config.simple_loss_threshold,
        horizon=config.horizon,
    )

    logger.info("=== Tham số mô phỏng ===")
    logger.info("%s", asdict(config))
    logger.info("=== Kết quả mô phỏng ===")
    logger.info("simulate_cpnr -> P(call)=%.4f, CPNR=%.4f", sim_metrics.p_call, sim_metrics.cpnr)
    logger.info(
        "Bruteforce     -> P(call)=%.4f, CPNR=%.4f",
        brute_p_call,
        brute_cpnr,
    )
    logger.info("=== Thống kê lịch sử ===")
    logger.info("Historical     -> P(call)=%.4f, LossGivenCall=%.4f", hist_p_call, hist_cpnr)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm chứng chéo kết quả CPNR")
    parser.add_argument("--price-path", type=Path, default=Path("prices_brokerage.csv"), help="Đường dẫn dữ liệu giá")
    parser.add_argument("--ticker", required=True, help="Mã cổ phiếu cần kiểm chứng")
    parser.add_argument("--n-sim", type=int, default=500, help="Số lần mô phỏng Monte Carlo")
    parser.add_argument("--horizon", type=int, default=60, help="Số ngày mô phỏng")
    parser.add_argument("--loss-threshold", type=float, help="Ngưỡng drawdown để xác định margin call")
    parser.add_argument("--seed", type=int, default=42, help="Seed cho bộ sinh số ngẫu nhiên")
    parser.add_argument("--verbose", action="store_true", help="Bật log debug")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_kwargs = {
        "n_sim": args.n_sim,
        "horizon": args.horizon,
        "random_seed": args.seed,
    }
    if args.loss_threshold is not None:
        config_kwargs["simple_loss_threshold"] = args.loss_threshold

    config = MetricsConfig(**config_kwargs)
    verify_cpnr(
        price_path=args.price_path,
        ticker=args.ticker,
        config=config,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
