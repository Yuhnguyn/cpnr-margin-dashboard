"""Plotly chart helpers for the risk dashboard."""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _grade_order(df: pd.DataFrame) -> list[str]:
    if pd.api.types.is_categorical_dtype(df["grade"]):
        return [str(g) for g in df["grade"].cat.categories]
    return sorted(df["grade"].dropna().astype(str).unique())


def histogram_metric(
    df: pd.DataFrame,
    column: str,
    *,
    bins: Iterable[float] | None = None,
    title: str,
    xaxis_title: str,
) -> go.Figure:
    bin_values: Optional[list[float]] = list(bins) if bins is not None else None
    fig = px.histogram(
        df,
        x=column,
        nbins=None if bin_values is None else max(len(bin_values) - 1, 1),
        color="grade",
        category_orders={"grade": _grade_order(df)},
        opacity=0.8,
    )
    if bin_values is not None and len(bin_values) >= 2:
        fig.update_traces(
            xbins=dict(start=min(bin_values), end=max(bin_values), size=bin_values[1] - bin_values[0])
        )
    fig.update_layout(
        title=title,
        bargap=0.05,
        xaxis_title=xaxis_title,
        yaxis_title="Số lượng mã",
        legend_title="Grade",
    )
    return fig


def scatter_pcall_vs_return(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df,
        x="p_call",
        y="mean_return",
        color="grade",
        size="cpnr",
        hover_data={
            "ticker": True,
            "p_call": ":.2%",
            "cpnr": ":.2%",
            "mean_return": ":.2%",
            "std_return": ":.2%",
        },
        category_orders={"grade": _grade_order(df)},
    )
    fig.update_layout(
        title="Trade-off: P(call) vs Lợi nhuận kỳ vọng",
        xaxis_title="P(call)",
        yaxis_title="Mean return",
        legend_title="Grade",
    )
    return fig


def boxplot_by_grade(df: pd.DataFrame, column: str, title: str, yaxis_title: str) -> go.Figure:
    fig = px.box(
        df,
        x="grade",
        y=column,
        color="grade",
        category_orders={"grade": _grade_order(df)},
    )
    fig.update_layout(
        title=title,
        xaxis_title="Grade",
        yaxis_title=yaxis_title,
        showlegend=False,
    )
    return fig
