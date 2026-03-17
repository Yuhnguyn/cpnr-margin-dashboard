"""Pipeline hợp nhất: mô phỏng CPNR dạng simple cho danh mục cổ phiếu."""

from __future__ import annotations

import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.data_io import load_adjusted_ranks, load_price_history
from analysis.logging_utils import configure_logging, get_logger
from analysis.metrics_config import MetricsConfig
from analysis.preprocessing import ReturnSeries, build_return_series, classify_states
from analysis.risk_engine import compute_simple_cpnr, generate_paths
from analysis.risk_metrics import RiskResult
from analysis.visualization import plot_price_paths


logger = get_logger(__name__)


def create_synthetic_series(ticker: str, n_days: int = 252, seed: Optional[int] = None) -> ReturnSeries:
    """Sinh chuỗi giá giả lập cho trường hợp thiếu dữ liệu."""

    rng = np.random.default_rng(seed or abs(hash(ticker)) % (2**32))
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    simple_ret = pd.Series(rng.lognormal(mean=0.0, sigma=0.02, size=n_days) - 1, index=dates)
    prices = 100 * (1 + simple_ret).cumprod()
    log_ret = np.log1p(simple_ret)
    states = classify_states(log_ret)
    common_idx = simple_ret.index.intersection(states.index)
    return ReturnSeries(
        dates=common_idx,
        prices=pd.Series(prices, index=dates).loc[common_idx],
        simple_returns=simple_ret.loc[common_idx],
        log_returns=log_ret.loc[common_idx],
        states=states.loc[common_idx],
    )


def extract_grade(row: pd.Series) -> str:
    for key in ("grade_adj", "Grade", "grade"):
        if key in row and pd.notna(row[key]):
            value = str(row[key]).strip()
            if value:
                return value.upper()
    return ""


def prepare_return_series(
    prices_df: pd.DataFrame,
    ticker: str,
    *,
    config: MetricsConfig,
) -> ReturnSeries:
    """Tạo chuỗi lợi nhuận sạch cho một mã, fallback sang dữ liệu giả nếu thiếu."""

    try:
        series = build_return_series(prices_df, ticker)
    except ValueError as exc:
        logger.warning("%s - %s. Sinh dữ liệu giả lập.", ticker, exc)
        series = create_synthetic_series(ticker, n_days=max(config.horizon, 252))

    if series.simple_returns.size < config.horizon:
        logger.warning("%s có ít hơn %s ngày dữ liệu. Dùng chuỗi giả lập.", ticker, config.horizon)
        series = create_synthetic_series(ticker, n_days=max(config.horizon, 252))

    return series


def run_pipeline(
    adjust_path: Path,
    price_path: Path,
    output_dir: Path,
    *,
    config: MetricsConfig,
) -> pd.DataFrame:
    adjust_df = load_adjusted_ranks(adjust_path)
    prices_df = load_price_history(price_path)

    risk_records: List[RiskResult] = []

    figures_dir = output_dir / "figures"

    for idx, row in adjust_df.iterrows():
        ticker = row["Ticker"]
        grade = extract_grade(row)

        logger.info("Xử lý %s (grade %s)", ticker, grade or "N/A")

        series = prepare_return_series(prices_df, ticker, config=config)
        paths = generate_paths(series, ticker=ticker, grade=grade, config=config)
        simple_metrics = compute_simple_cpnr(series, ticker=ticker, grade=grade, config=config)

        plot_price_paths(
            paths.cum_returns,
            ticker=ticker,
            output_path=figures_dir / f"{ticker}_paths.png",
        )

        risk_records.append(
            RiskResult(
                ticker=ticker,
                grade=grade or "N/A",
                p_call=simple_metrics.p_call,
                cpnr=simple_metrics.cpnr,
                mean_return=simple_metrics.mean_return,
                std_return=simple_metrics.std_return,
            )
        )

    risk_df = pd.DataFrame([asdict(r) for r in risk_records])
    risk_df = risk_df.sort_values("cpnr", ascending=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    risk_path = output_dir / "cpnr_results.csv"
    risk_df.to_csv(risk_path, index=False)

    logger.info("Đã lưu bảng CPNR tại %s", risk_path.resolve())

    return risk_df


def main() -> None:
    configure_logging()
    base_dir = Path.cwd()
    adjust_path = base_dir / "adjust_rank.csv"
    price_path = base_dir / "prices_brokerage.csv"
    output_dir = base_dir / "output"

    config = MetricsConfig()

    try:
        run_pipeline(
            adjust_path=adjust_path,
            price_path=price_path,
            output_dir=output_dir,
            config=config,
        )
    except Exception as exc:  # pragma: no cover - main guard
        logger.exception("Pipeline thất bại: %s", exc)
        raise


if __name__ == "__main__":
    main()
