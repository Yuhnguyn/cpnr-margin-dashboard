from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

try:
    # Prefer the vnstock3 package when it is available
    from vnstock3 import Vnstock
except ModuleNotFoundError:
    try:
        # Fallback to the legacy package name that is available on PyPI
        from vnstock import Vnstock  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - environment issue
        raise ModuleNotFoundError(
            "Cần cài đặt gói 'vnstock3' hoặc 'vnstock' để lấy dữ liệu giá"
        ) from exc


def load_tickers(path: str | Path) -> list[str]:
    """Read unique tickers from a CSV or Excel file."""
    file_path = Path(path)
    if not file_path.exists():
        msg = f"File chứa danh sách mã không tồn tại: {file_path}"
        raise FileNotFoundError(msg)

    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    if "Ticker" not in df.columns:
        msg = f"File {file_path} không có cột 'Ticker'"
        raise KeyError(msg)

    tickers = (
        df["Ticker"].dropna().astype(str).str.strip().str.upper().unique().tolist()
    )
    if not tickers:
        raise ValueError("Không tìm thấy mã cổ phiếu hợp lệ trong file đầu vào")

    logging.info("Loaded %s tickers from %s", len(tickers), file_path)
    return tickers


TICKER_SOURCE = Path("final_rank.csv")



# Hàm lấy dữ liệu giá cho từng mã
def get_price_data(ticker: str, start: str = "2020-01-01", end: str = "2026-01-01"):
    stock = Vnstock().stock(symbol=ticker, source="VCI")
    try:
        price_df = stock.quote.history(start=start, end=end)
        price_df['ticker'] = ticker
        return price_df
    except Exception as e:
        print(f"Lỗi khi lấy dữ liệu {ticker}: {e}")
        return None

def fetch_all_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    all_prices: list[pd.DataFrame] = []
    for ticker in tickers:
        data = get_price_data(ticker, start=start, end=end)
        if data is not None and not data.empty:
            all_prices.append(data)

    if not all_prices:
        raise RuntimeError("Không thu thập được dữ liệu giá nào")

    return pd.concat(all_prices, ignore_index=True)


def main(
    ticker_source: Path | None = TICKER_SOURCE,
    start: str = "2020-01-01",
    end: str = "2026-01-01",
    output: Path = Path("prices_brokerage.csv"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sources_to_try: list[Path] = []
    if ticker_source is not None:
        sources_to_try.append(Path(ticker_source))

    resolved_source: Path | None = None
    for candidate in sources_to_try:
        if candidate.exists():
            resolved_source = candidate
            break

    if resolved_source is None:
        raise FileNotFoundError(
            "Không tìm thấy file chứa danh sách mã. Vui lòng cung cấp tham số 'ticker_source'."
        )

    tickers = load_tickers(resolved_source)
    logging.info("Bắt đầu tải dữ liệu cho %s mã", len(tickers))

    price_data = fetch_all_prices(tickers, start=start, end=end)
    price_data.to_csv(output, index=False)
    logging.info("Đã lưu dữ liệu giá vào %s", output.resolve())


if __name__ == "__main__":
    main()
