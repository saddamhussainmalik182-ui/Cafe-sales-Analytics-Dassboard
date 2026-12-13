"""Feature engineering for the cafe sales dataset.

Usage:
    from src.features import add_features
    features_df = add_features(clean_df)

Each new column answers a business question (see the notebook for the full list).
Rows without a date get empty date features; nothing is guessed.
"""
from __future__ import annotations

import pandas as pd

DATE_COL = "Transaction Date"
UNKNOWN_LABEL = "Unknown"

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
WEEKEND_DAYS = [5, 6]  # Monday = 0, so 5 and 6 are Saturday and Sunday. Change if the cafe's weekend differs.

# Group items into categories. Items not listed here become "Other".
ITEM_CATEGORIES = {
    "Coffee": "Drinks", "Tea": "Drinks", "Juice": "Drinks", "Smoothie": "Drinks",
    "Sandwich": "Meals", "Salad": "Meals",
    "Cake": "Sweet Treats", "Cookie": "Sweet Treats",
}
CASHLESS_METHODS = ["Credit Card", "Digital Wallet"]

SPEND_BINS = [0, 5, 10, 15, float("inf")]  # [0,5) [5,10) [10,15) [15,inf)
SPEND_LABELS = ["Small (under 5)", "Medium (5 to 9.99)", "Large (10 to 14.99)", "Premium (15+)"]
BASKET_BINS = [0, 1, 3, float("inf")]  # (0,1] (1,3] (3,inf)
BASKET_LABELS = ["1 unit", "2-3 units", "4+ units"]
PRICE_BINS = [0, 2, 4, float("inf")]  # [0,2) [2,4) [4,inf)
PRICE_LABELS = ["Budget (under 2)", "Standard (2 to 3.99)", "Premium (4+)"]

FEATURE_COLUMNS = [
    "Year", "Month", "Month Name", "Year-Month", "Quarter", "Weekday", "Weekday Number", "Is Weekend",
    "Item Category", "Basket Size", "Spend Band", "Price Tier",
    "Is Takeaway", "Is Cashless", "Is Complete Record",
]


def _bin_or_unknown(values: pd.Series, bins: list, labels: list, right: bool) -> pd.Series:
    """Put numbers into labelled groups; missing numbers become 'Unknown'."""
    groups = pd.cut(values.astype("float64"), bins=bins, labels=labels, right=right)
    return groups.astype("string").fillna(UNKNOWN_LABEL)


def _yes_no_or_missing(answer: pd.Series, known: pd.Series) -> pd.Series:
    """True/False where the source value is known, empty where it is 'Unknown'."""
    return answer.astype("boolean").mask(~known)


def add_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the cleaned data with the new feature columns added."""
    df = clean_df.copy()
    dates = pd.to_datetime(df[DATE_COL])

    # ---- Date parts (Q2: monthly trend, Q3: busiest weekday) ----
    df["Year"] = dates.dt.year.astype("Int64")
    df["Month"] = dates.dt.month.astype("Int64")
    df["Month Name"] = pd.Categorical(dates.dt.month_name(), categories=MONTH_ORDER, ordered=True)
    df["Year-Month"] = dates.dt.strftime("%Y-%m")  # sorts correctly as text
    df["Quarter"] = dates.dt.quarter.astype("Int64")
    df["Weekday"] = pd.Categorical(dates.dt.day_name(), categories=WEEKDAY_ORDER, ordered=True)
    df["Weekday Number"] = (dates.dt.dayofweek + 1).astype("Int64")  # 1 = Monday
    df["Is Weekend"] = (dates.dt.dayofweek.isin(WEEKEND_DAYS)).astype("boolean").mask(dates.isna())

    # ---- Product and basket groups (Q1: items, Q6: spend per sale) ----
    df["Item Category"] = df["Item"].map(ITEM_CATEGORIES).fillna("Other")
    df.loc[df["Item"] == UNKNOWN_LABEL, "Item Category"] = UNKNOWN_LABEL
    df["Basket Size"] = _bin_or_unknown(df["Quantity"], BASKET_BINS, BASKET_LABELS, right=True)
    df["Spend Band"] = _bin_or_unknown(df["Total Spent"], SPEND_BINS, SPEND_LABELS, right=False)
    df["Price Tier"] = _bin_or_unknown(df["Price Per Unit"], PRICE_BINS, PRICE_LABELS, right=False)

    # ---- Flags (Q4: payment, Q5: in-store vs takeaway) ----
    location_known = df["Location"] != UNKNOWN_LABEL
    payment_known = df["Payment Method"] != UNKNOWN_LABEL
    df["Is Takeaway"] = _yes_no_or_missing(df["Location"] == "Takeaway", location_known)
    df["Is Cashless"] = _yes_no_or_missing(df["Payment Method"].isin(CASHLESS_METHODS), payment_known)

    # ---- Data quality flag (Q7): every important field is known ----
    df["Is Complete Record"] = (
        (df["Item"] != UNKNOWN_LABEL) & payment_known & location_known
        & df[["Quantity", "Price Per Unit", "Total Spent", DATE_COL]].notna().all(axis=1)
    ).astype("boolean")
    return df
