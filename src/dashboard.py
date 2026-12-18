"""Helper functions for the Streamlit dashboard.

Pure pandas, no Streamlit, so every function can be tested on its own.
"""
from __future__ import annotations

import pandas as pd

DISPLAY_COLUMNS = ["Transaction ID", "Transaction Date", "Item", "Item Category", "Quantity",
                   "Price Per Unit", "Total Spent", "Payment Method", "Location"]
SEARCH_COLUMNS = ["Transaction ID", "Item", "Item Category", "Payment Method", "Location"]


def filter_dimensions(df: pd.DataFrame, categories, items, locations, payments) -> pd.DataFrame:
    """Keep rows whose category, item, location and payment method are selected."""
    mask = (df["Item Category"].isin(categories) & df["Item"].isin(items)
            & df["Location"].isin(locations) & df["Payment Method"].isin(payments))
    return df[mask]


def filter_dates(df: pd.DataFrame, start, end, include_undated: bool) -> pd.DataFrame:
    """Keep rows dated between start and end. Optionally keep sales that have no valid date."""
    dates = df["Transaction Date"]
    keep = dates.between(pd.Timestamp(start), pd.Timestamp(end))
    if include_undated:
        keep = keep | dates.isna()
    return df[keep]


def previous_window(start, end) -> tuple:
    """The period of equal length that ends the day before `start`."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = (end - start).days + 1
    previous_end = start - pd.Timedelta(days=1)
    return previous_end - pd.Timedelta(days=days - 1), previous_end


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for a set of sales."""
    known = df["Total Spent"].dropna()
    return {
        "revenue": float(known.sum()),
        "sales": len(df),
        "avg_sale": float(known.mean()) if len(known) else 0.0,
        "units": int(df["Quantity"].sum()) if len(df) else 0,
        "complete_share": float(df["Is Complete Record"].astype(float).mean() * 100) if len(df) else 0.0,
        "known_totals": len(known),
    }


def kpi_change(current: float, previous: float):
    """Percent change versus the previous period, or None if it cannot be computed."""
    if previous is None or previous == 0 or pd.isna(previous):
        return None
    return (current / previous - 1) * 100


def search_rows(df: pd.DataFrame, text: str, columns=SEARCH_COLUMNS) -> pd.DataFrame:
    """Case-insensitive search across several text columns."""
    text = (text or "").strip().lower()
    if not text:
        return df
    mask = pd.Series(False, index=df.index)
    for column in columns:
        mask |= df[column].astype("string").str.lower().str.contains(text, regex=False, na=False)
    return df[mask]
