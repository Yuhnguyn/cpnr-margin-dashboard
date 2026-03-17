"""Constants and simple configuration for the risk dashboard."""

from __future__ import annotations

from pathlib import Path


# Path to project root (one level up from the dashboard folder).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default location of the CPNR simulation results.
RESULTS_CSV_PATH = PROJECT_ROOT / "output" / "cpnr_results.csv"

# Thresholds for highlighting risk metrics in the UI.
PCALL_ALERT_THRESHOLD = 0.3
CPNR_ALERT_THRESHOLD = 0.4

# Limits for the histogram bins.
PCALL_BINS = [i / 20 for i in range(0, 21)]  # 0.0 → 1.0 step 0.05
CPNR_BINS = [i / 20 for i in range(0, 21)]

# Default number of rows to highlight in the top risk table.
TOP_RISK_COUNT = 5

# Path to the historical price dataset used for rendering simulation fan charts.
PRICE_HISTORY_PATH = PROJECT_ROOT / "prices_brokerage.csv"

# Default simulation parameters for dashboard visualisations.
SIM_CONFIG = {
    "n_sim": 2000,
    "horizon": 60,
    "random_seed": 42,
}

# Percentile levels to compute from simulated price paths.
SIM_PERCENTILES = (5, 25, 50, 75, 95)
