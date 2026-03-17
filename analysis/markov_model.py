"""Các hàm xây dựng chuỗi Markov từ dữ liệu trạng thái."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

STATE_VALUES: Sequence[int] = (-1, 0, 1)
STATE_TO_INDEX = {state: idx for idx, state in enumerate(STATE_VALUES)}


def build_transition_matrix(states: pd.Series) -> np.ndarray:
    """Tính ma trận chuyển 3x3 từ chuỗi trạng thái."""

    if states.empty or states.shape[0] < 2:
        logger.warning("Chuỗi trạng thái quá ngắn, sử dụng ma trận đồng nhất")
        return np.eye(len(STATE_VALUES)) / len(STATE_VALUES)

    matrix = np.zeros((3, 3), dtype=float)
    shifted = states.shift(-1).dropna()
    current = states.loc[shifted.index]

    for cur, nxt in zip(current, shifted, strict=False):
        if cur not in STATE_TO_INDEX or nxt not in STATE_TO_INDEX:
            continue
        matrix[STATE_TO_INDEX[cur], STATE_TO_INDEX[nxt]] += 1

    row_sums = matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = np.divide(matrix, row_sums, where=row_sums != 0)

    for idx, row_sum in enumerate(row_sums.flatten()):
        if row_sum == 0:
            normalized[idx, :] = 1 / len(STATE_VALUES)
    return normalized


def compute_stationary_distribution(matrix: np.ndarray, max_iter: int = 1000, tol: float = 1e-8) -> np.ndarray:
    """Tính phân phối dừng bằng phương pháp lũy thừa."""

    if matrix.shape != (3, 3):
        raise ValueError("Ma trận chuyển phải 3x3")

    dist = np.ones(3) / 3
    for _ in range(max_iter):
        new_dist = dist @ matrix
        if np.linalg.norm(new_dist - dist, ord=1) < tol:
            return new_dist
        dist = new_dist
    logger.warning("Không hội tụ phân phối dừng sau %s vòng lặp", max_iter)
    return dist


def choose_initial_state(states: pd.Series) -> int:
    """Chọn trạng thái khởi tạo cho mô phỏng."""

    if states.empty:
        return 0
    last_state = int(states.iloc[-1])
    if last_state not in STATE_TO_INDEX:
        return 0
    return last_state

