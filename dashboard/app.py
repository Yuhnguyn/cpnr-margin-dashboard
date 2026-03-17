from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

# Ensure the project root is importable when running as a script.
_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import settings
from dashboard.services.results_loader import ResultsBundle, ResultsLoadError, load_results
from dashboard.services.simulation_provider import SimulationLoadError, get_simulation_summary


st.set_page_config(
    page_title="CPNR Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=120)
def _load_cached_results() -> ResultsBundle:
    return load_results()


def _format_timestamp(ts: datetime | None) -> str:
    if ts is None:
        return "Không xác định"
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _default_slider_range(min_val: float, max_val: float, pad: float = 0.01) -> Tuple[float, float]:
    if min_val == max_val:
        min_val = max(0.0, min_val - pad)
        max_val = min(1.0, max_val + pad)
    return (min_val, max_val)


def _filter_dataframe(
    df: pd.DataFrame,
    *,
    selected_grades: Iterable[str],
    selected_tickers: Iterable[str],
    pcall_range: tuple[float, float],
    cpnr_range: tuple[float, float],
    only_high_risk: bool,
) -> pd.DataFrame:
    filtered = df.copy()
    if selected_grades:
        filtered = filtered[filtered["grade"].isin(selected_grades)]
    if selected_tickers:
        filtered = filtered[filtered["ticker"].isin(selected_tickers)]

    filtered = filtered[
        (filtered["p_call"] >= pcall_range[0])
        & (filtered["p_call"] <= pcall_range[1])
        & (filtered["cpnr"] >= cpnr_range[0])
        & (filtered["cpnr"] <= cpnr_range[1])
    ]

    if only_high_risk:
        filtered = filtered[filtered["risk_flag"]]

    return filtered


def _inject_modern_theme() -> None:
    st.markdown(
        """
        <style>
            :root {
                --card-bg: #ffffff;
                --card-border: #e2e6f2;
                --card-shadow: 0 12px 24px rgba(15, 23, 42, 0.08);
                --accent: #2563eb;
                --accent-soft: rgba(37, 99, 235, 0.08);
            }
            .risk-card {
                background: var(--card-bg);
                border: 1px solid var(--card-border);
                border-radius: 16px;
                padding: 24px;
                box-shadow: var(--card-shadow);
            }
            .hero-metric {
                font-size: 14px;
                color: #64748b;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }
            .hero-value {
                font-size: 28px;
                font-weight: 700;
                color: #0f172a;
            }
            .hero-subtext {
                font-size: 13px;
                color: #94a3b8;
            }
            .alert-chip {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 6px 12px;
                border-radius: 999px;
                font-size: 12px;
                font-weight: 600;
                background: var(--accent-soft);
                color: #1d4ed8;
            }
            .timeline-item {
                border-left: 2px solid #e2e8f0;
                padding-left: 16px;
                margin-left: 8px;
                position: relative;
                margin-bottom: 18px;
            }
            .timeline-item::before {
                content: "";
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: #1d4ed8;
                position: absolute;
                left: -6px;
                top: 4px;
            }
            .timeline-title {
                font-weight: 600;
                color: #0f172a;
            }
            .timeline-meta {
                font-size: 12px;
                color: #64748b;
            }
            .action-list li {
                margin-bottom: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero_card(container: DeltaGenerator, title: str, value: str, subtitle: str, variant: str = "default") -> None:
    alert_color = "#ef4444" if variant == "danger" else "#f59e0b" if variant == "warn" else "#0f172a"
    container.markdown(
        f"""
        <div class="risk-card">
            <div class="hero-metric">{title}</div>
            <div class="hero-value" style="color: {alert_color};">{value}</div>
            <div class="hero-subtext">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_alert_timeline(df: pd.DataFrame, reference_time: datetime | None) -> list[dict[str, str]]:
    if df.empty:
        return []

    top_alerts = df.nlargest(settings.TOP_RISK_COUNT, ["p_call", "cpnr"])
    ts_str = _format_timestamp(reference_time)
    timeline = []
    for _, row in top_alerts.iterrows():
        severity = "Critical" if row["p_call"] >= 0.4 or row["cpnr"] >= 0.5 else "High"
        message = f"{row['ticker']} vượt ngưỡng P(call) {row['p_call']*100:.1f}% - CPNR {row['cpnr']*100:.1f}%."
        timeline.append({"severity": severity, "message": message, "timestamp": ts_str})
    return timeline


def _render_alert_timeline(container: DeltaGenerator, timeline: list[dict[str, str]]) -> None:
    if not timeline:
        container.info("Chưa ghi nhận cảnh báo nào.")
        return
    items_html = "".join(
        [
            (
                "<div class=\"timeline-item\">"
                f"<div class=\"timeline-title\">{event['message']}</div>"
                f"<div class=\"timeline-meta\">{event['severity']} • {event['timestamp']}</div>"
                "</div>"
            )
            for event in timeline
        ]
    )
    container.markdown(f'<div class="risk-card">{items_html}</div>', unsafe_allow_html=True)


def _render_top_risk(container: DeltaGenerator, df: pd.DataFrame) -> None:
    if df.empty:
        container.info("Không có mã nào thỏa điều kiện cảnh báo.")
        return

    top_risk = df.nlargest(settings.TOP_RISK_COUNT, ["p_call", "cpnr"]).copy()
    top_risk["Action"] = np.where(
        top_risk["p_call"] >= settings.PCALL_ALERT_THRESHOLD,
        "Tăng ký quỹ / giảm đòn bẩy",
        "Theo dõi thêm",
    )

    container.dataframe(
        top_risk[
            [
                "ticker",
                "grade",
                "p_call_pct",
                "cpnr_pct",
                "mean_return_pct",
                "std_return_pct",
                "Action",
            ]
        ].rename(
            columns={
                "ticker": "Ticker",
                "grade": "Grade",
                "p_call_pct": "P(call) (%)",
                "cpnr_pct": "CPNR (%)",
                "mean_return_pct": "Mean return (%)",
                "std_return_pct": "Std return (%)",
            }
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "P(call) (%)": st.column_config.NumberColumn("P(call) (%)", format="%.2f"),
            "CPNR (%)": st.column_config.NumberColumn("CPNR (%)", format="%.2f"),
            "Mean return (%)": st.column_config.NumberColumn("Mean return (%)", format="%.2f"),
            "Std return (%)": st.column_config.NumberColumn("Std return (%)", format="%.2f"),
        },
    )


def _render_simulation_box(container: DeltaGenerator, df: pd.DataFrame) -> None:
    if df.empty:
        container.info("Chưa có dữ liệu để mô phỏng đường giá.")
        return
    tickers = df["ticker"].unique().tolist()
    ticker = container.selectbox("Chọn ticker để mô phỏng", tickers, key="sim_ticker")
    ticker_row = df[df["ticker"] == ticker].iloc[0]
    grade_value = ticker_row["grade"]
    grade_str = str(grade_value) if not pd.isna(grade_value) else None

    try:
        summary = get_simulation_summary(ticker, grade_str)
    except SimulationLoadError as exc:
        container.error(str(exc))
        return

    chart_df = summary.percentiles
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["p95"],
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["p05"],
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.12)",
            line=dict(width=0),
            name="Dải 5-95%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["p75"],
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["p25"],
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.22)",
            line=dict(width=0),
            name="Dải 25-75%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["p50"],
            line=dict(color="#1d4ed8", width=2.4),
            name="Median",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["day"],
            y=chart_df["mean"],
            line=dict(color="#9333ea", width=2, dash="dash"),
            name="Mean",
        )
    )
    fig.update_layout(
        height=360,
        margin=dict(l=24, r=24, t=40, b=24),
        title=f"Fan chart mô phỏng thực tế cho {ticker}",
        xaxis_title="Ngày mô phỏng",
        yaxis_title="Tỷ lệ giá trị danh mục (base = 1)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    container.plotly_chart(fig, use_container_width=True)
    container.caption(
        f"Mô phỏng {summary.n_sim} đường giá trong {summary.horizon} ngày. "
        "Dải 5-95% và 25-75% thể hiện phạm vi biến động kỳ vọng.",
    )
    commentary = _fan_chart_commentary(summary, ticker_row)
    if commentary:
        container.markdown("\n".join(f"- {line}" for line in commentary))


def _format_ratio_change(value: float) -> str:
    return f"{(value - 1) * 100:+.1f}%"


def _fan_chart_commentary(summary, ticker_row: pd.Series) -> list[str]:
    percentiles = summary.percentiles
    if percentiles.empty:
        return []

    final = percentiles.iloc[-1]
    p05 = float(final.get("p05", np.nan))
    p95 = float(final.get("p95", np.nan))
    p25 = float(final.get("p25", np.nan))
    p75 = float(final.get("p75", np.nan))
    median = float(final.get("p50", np.nan))
    mean = float(final.get("mean", np.nan))

    comments: list[str] = []
    if not np.isnan(p05) and not np.isnan(p95):
        comments.append(
            f"Trong {summary.horizon} ngày, 90% kịch bản nằm trong khoảng { _format_ratio_change(p05)} đến { _format_ratio_change(p95)}."
        )

    if not np.isnan(p25) and not np.isnan(p75):
        width50 = (p75 - p25) * 100
        if width50 < 8:
            vol_text = "biến động thấp"
        elif width50 < 18:
            vol_text = "biến động vừa"
        else:
            vol_text = "biến động cao"
        comments.append(f"Dải 25-75% rộng {width50:.1f} điểm %, gợi ý {vol_text}.")

    if not np.isnan(mean) and not np.isnan(median):
        skew = mean - median
        if skew > 0.01:
            skew_text = "phân phối nghiêng về kịch bản tích cực hơn median."
        elif skew < -0.01:
            skew_text = "đuôi rủi ro dày hơn median, nên siết quản trị rủi ro."
        else:
            skew_text = "phân phối khá cân bằng quanh median."
        comments.append(f"Đường mean so với median cho thấy {skew_text}")

    p_call = float(ticker_row.get("p_call", np.nan))
    if not np.isnan(p_call):
        if p_call >= settings.PCALL_ALERT_THRESHOLD:
            comments.append(f"P(call) hiện tại {p_call*100:.1f}% — ưu tiên tăng ký quỹ hoặc giảm đòn bẩy.")
        else:
            comments.append(f"P(call) {p_call*100:.1f}% — rủi ro margin call vẫn trong ngưỡng kiểm soát.")

    return comments


def _render_heatmap_box(container: DeltaGenerator, df: pd.DataFrame) -> None:
    if df.empty:
        container.info("Không có dữ liệu để hiển thị heatmap.")
        return

    heat_fig = px.density_heatmap(
        df,
        x="p_call",
        y="cpnr",
        nbinsx=12,
        nbinsy=12,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"p_call": "P(call)", "cpnr": "CPNR"},
    )
    heat_fig.update_layout(
        height=360,
        margin=dict(l=24, r=24, t=40, b=40),
        title="Bản đồ nhiệt rủi ro (đếm số mã theo vùng P(call)/CPNR)",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    container.plotly_chart(heat_fig, use_container_width=True)


def _compute_action_items(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["Không có cảnh báo trong bộ lọc hiện tại."]

    high_risk = df[df["risk_flag"]]
    actions: list[str] = []
    if not high_risk.empty:
        worst = high_risk.nlargest(3, "p_call")
        tickers = ", ".join(worst["ticker"])
        actions.append(f"Tăng ký quỹ/giảm đòn bẩy cho: {tickers}.")

    negative_sharpe = df[df["sharpe_proxy"] < 0]
    if not negative_sharpe.empty:
        tickers = ", ".join(negative_sharpe["ticker"].head(3))
        actions.append(f"Rà soát danh mục Sharpe âm: {tickers}.")

    low_vol = df[df["std_return"] < 0.02]
    if not low_vol.empty:
        tickers = ", ".join(low_vol["ticker"].head(3))
        actions.append(f"Kiểm tra lại dữ liệu biến động thấp bất thường: {tickers}.")

    if not actions:
        actions.append("Tiếp tục theo dõi, chưa có yêu cầu hành động khẩn.")
    return actions


def _render_action_box(container: DeltaGenerator, df: pd.DataFrame) -> None:
    actions = _compute_action_items(df)
    list_items = "".join(f"<li>{item}</li>" for item in actions)
    container.markdown(
        f"""
        <div class="risk-card">
            <div class="hero-metric" style="color:#0f172a; letter-spacing:normal;">Khuyến nghị hành động</div>
            <ul class="action-list">{list_items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_data_download(container: DeltaGenerator, df: pd.DataFrame) -> None:
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    container.download_button(
        "Tải dữ liệu đã lọc (.csv)",
        data=csv_bytes,
        file_name="cpnr_filtered_results.csv",
        mime="text/csv",
        use_container_width=True,
    )


def _compute_stress_delta(df: pd.DataFrame, multiplier: float = 1.25) -> tuple[float, float]:
    if df.empty:
        return (0.0, 0.0)
    stress_pcall = np.clip(df["p_call"] * multiplier, 0, 1).mean()
    stress_cpnr = np.clip(df["cpnr"] * multiplier, 0, 1).mean()
    base_pcall = df["p_call"].mean()
    base_cpnr = df["cpnr"].mean()
    return (stress_pcall - base_pcall, stress_cpnr - base_cpnr)


def _render_stress_toggle(container: DeltaGenerator, df: pd.DataFrame) -> None:
    with container.expander("Stress test nhanh", expanded=False):
        st.write("Tăng 25% P(call) và CPNR để giả lập kịch bản ngặt hơn.")
        delta_pcall, delta_cpnr = _compute_stress_delta(df)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Δ P(call)", f"{delta_pcall*100:+.2f}%")
        with col2:
            st.metric("Δ CPNR", f"{delta_cpnr*100:+.2f}%")
        if delta_pcall > 0.05 or delta_cpnr > 0.05:
            st.warning("Stress test cho thấy rủi ro tăng mạnh, cân nhắc phòng vệ.")
        else:
            st.success("Stress test không làm rủi ro tăng đáng kể.")


def _render_hero_row(df: pd.DataFrame) -> None:
    col1, col2, col3, col4 = st.columns(4, gap="medium")

    total_codes = len(df)
    avg_pcall = df["p_call"].mean() if not df.empty else 0.0
    avg_cpnr = df["cpnr"].mean() if not df.empty else 0.0
    high_risk_ratio = df["risk_flag"].mean() if not df.empty else 0.0
    worst_drawdown = (df["mean_return"] - df["std_return"]).min() if not df.empty else 0.0

    variant_pcall = "danger" if avg_pcall >= 0.4 else "warn" if avg_pcall >= 0.25 else "default"
    variant_cpnr = "danger" if avg_cpnr >= 0.45 else "warn" if avg_cpnr >= 0.3 else "default"
    variant_highrisk = "danger" if high_risk_ratio >= 0.4 else "warn" if high_risk_ratio >= 0.2 else "default"
    variant_drawdown = "danger" if worst_drawdown <= -0.35 else "warn" if worst_drawdown <= -0.2 else "default"

    _hero_card(
        col1,
        "Mã theo dõi",
        f"{total_codes}",
        "Tổng số mã trong bộ lọc.",
    )
    _hero_card(
        col2,
        "P(call) trung bình",
        f"{avg_pcall*100:.2f}%",
        "Xác suất margin call bình quân.",
        variant=variant_pcall,
    )
    _hero_card(
        col3,
        "CPNR trung bình",
        f"{avg_cpnr*100:.2f}%",
        "Khả năng lỗ thêm sau call.",
        variant=variant_cpnr,
    )
    _hero_card(
        col4,
        "Drawdown xấu nhất",
        f"{worst_drawdown*100:.2f}%",
        "Mean - Std return tối thiểu.",
        variant=variant_drawdown,
    )


def _render_sidebar_filters(df: pd.DataFrame) -> tuple[list[str], list[str], tuple[float, float], tuple[float, float], bool]:
    grade_categories = [str(g) for g in df["grade"].cat.categories]
    all_tickers = df["ticker"].unique().tolist()

    st.sidebar.header("Bộ lọc")
    grade_selection = st.sidebar.multiselect("Grade", grade_categories, default=grade_categories)
    ticker_selection = st.sidebar.multiselect("Ticker", all_tickers, default=[])

    pcall_min, pcall_max = float(df["p_call"].min()), float(df["p_call"].max())
    cpnr_min, cpnr_max = float(df["cpnr"].min()), float(df["cpnr"].max())

    default_pcall_range = _default_slider_range(pcall_min, pcall_max)
    default_cpnr_range = _default_slider_range(cpnr_min, cpnr_max)

    pcall_range = st.sidebar.slider(
        "Khoảng P(call)",
        min_value=0.0,
        max_value=1.0,
        value=default_pcall_range,
        step=0.01,
    )
    cpnr_range = st.sidebar.slider(
        "Khoảng CPNR",
        min_value=0.0,
        max_value=1.0,
        value=default_cpnr_range,
        step=0.01,
    )

    only_high_risk = st.sidebar.checkbox("Chỉ hiển thị mã cảnh báo", value=False)

    if st.sidebar.button("Làm mới dữ liệu"):
        _load_cached_results.clear()
        st.experimental_rerun()

    return grade_selection, ticker_selection, pcall_range, cpnr_range, only_high_risk


def main() -> None:
    _inject_modern_theme()
    st.title("Dashboard quản trị rủi ro CPNR")
    st.caption("Tổng quan xác suất margin call và hậu quả theo mô hình Markov Monte Carlo.")

    try:
        bundle = _load_cached_results()
    except ResultsLoadError as error:
        st.error(str(error))
        return

    df = bundle.data
    st.caption(f"File nguồn: `{bundle.source_path}` • Cập nhật: {_format_timestamp(bundle.last_modified)}")

    grade_selection, ticker_selection, pcall_range, cpnr_range, only_high_risk = _render_sidebar_filters(df)

    filtered_df = _filter_dataframe(
        df,
        selected_grades=grade_selection,
        selected_tickers=ticker_selection,
        pcall_range=pcall_range,
        cpnr_range=cpnr_range,
        only_high_risk=only_high_risk,
    )

    _render_hero_row(filtered_df)

    col_left, col_right = st.columns((1.2, 2), gap="large")

    with col_left:
        st.markdown("#### 🔥 Top 5 cổ phiếu rủi ro")
        _render_top_risk(st.container(), filtered_df)

        st.markdown("#### 📣 Cảnh báo gần đây")
        _render_alert_timeline(st.container(), _build_alert_timeline(filtered_df, bundle.last_modified))

        _render_stress_toggle(st.container(), filtered_df)

    with col_right:
        st.markdown("#### 📈 Mô phỏng đường giá")
        _render_simulation_box(st.container(), filtered_df)

        st.markdown("#### 🗺️ Bản đồ nhiệt rủi ro")
        _render_heatmap_box(st.container(), filtered_df)

    st.markdown("#### ✅ Hành động ưu tiên")
    _render_action_box(st.container(), filtered_df)

    st.markdown("#### 📄 Tải dữ liệu")
    _render_data_download(st.container(), filtered_df if not filtered_df.empty else df)


if __name__ == "__main__":
    main()
