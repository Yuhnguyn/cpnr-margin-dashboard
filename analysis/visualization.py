"""Hàm vẽ biểu đồ hỗ trợ phân tích kết quả CPNR."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .markov_model import STATE_VALUES


def plot_transition_heatmap(matrix: np.ndarray, ticker: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(STATE_VALUES)))
    ax.set_xticklabels(STATE_VALUES)
    ax.set_yticks(range(len(STATE_VALUES)))
    ax.set_yticklabels(STATE_VALUES)
    ax.set_xlabel("Trạng thái kế tiếp")
    ax.set_ylabel("Trạng thái hiện tại")
    ax.set_title(f"Markov transition - {ticker}")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    output_path = output_dir / f"transition_{ticker}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_cpnr_distribution(cpnr_values: Iterable[float], output_path: Path) -> Path:
    values = list(cpnr_values)
    if not values:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(values, bins=20, color="#1f77b4", edgecolor="white")
    ax.set_title("Phân phối CPNR")
    ax.set_xlabel("CPNR")
    ax.set_ylabel("Số lượng công ty")
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_price_paths(
    cum_paths: np.ndarray,
    ticker: str,
    output_path: Path,
    *,
    n_samples: int = 25,
) -> Path:
    """Vẽ một số đường giá mô phỏng để kiểm tra trực quan."""

    if cum_paths.size == 0:
        return output_path

    n_sim, horizon = cum_paths.shape
    sample_size = min(n_samples, n_sim)
    if sample_size <= 0:
        sample_size = min(10, n_sim)

    rng = np.random.default_rng(42)
    indices = (
        rng.choice(n_sim, size=sample_size, replace=False)
        if sample_size < n_sim
        else np.arange(n_sim)
    )
    days = np.arange(1, horizon + 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for idx in indices:
        ax.plot(days, cum_paths[idx], alpha=0.5)
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="P0")
    ax.set_title(f"Đường giá mô phỏng - {ticker}")
    ax.set_xlabel("Ngày")
    ax.set_ylabel("P_t / P_0")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
