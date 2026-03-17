"""Cấu hình nhỏ gọn cho mô hình CPNR đơn giản."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MetricsConfig:
    n_sim: int = 2000
    horizon: int = 30
    random_seed: int | None = 42
    simple_loss_threshold: float = -0.15
