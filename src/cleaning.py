"""Reusable cleaning pipeline for the cafe sales dataset.

Usage:
    from src.cleaning import clean_cafe_sales, validate_clean_data
    clean_df, cleaning_log = clean_cafe_sales(raw_df)
    validate_clean_data(clean_df)

Every step explains WHY it exists, and every step writes one line to the cleaning log.
The raw DataFrame passed in is never modified.
"""
from __future__ import annotations

import pandas as pd

# ---------- Settings ----------
PLACEHOLDERS = ["ERROR", "UNKNOWN", ""]  # words that mean "no real value" (upper case)
NUMERIC_COLS = ["Quantity", "Price Per Unit", "Total Spent"]
CATEGORY_COLS = ["Item", "Payment Method", "Location"]
DATE_COL = "Transaction Date"
ID_COL = "Transaction ID"
UNKNOWN_LABEL = "Unknown"
PRICE_LIST_MIN_SHARE = 0.95  # an item's price is trusted if 95%+ of its sales use it


def _add_log(log: list, step: str, issue: str, action: str, count: int, unit: str) -> None:
    log.append({"Step": step, "Issue": issue, "Action": action, "Count": int(count), "Unit": unit})


# ---------- Step 1: text ----------
def trim_text(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Remove spaces around every value. Why: 'Coffee ' and 'Coffee' would count as two items."""
    changed = 0
    for column in df.columns:
        original = df[column].astype("string")
        stripped = original.str.strip()
        changed += int((original.notna() & (original != stripped)).sum())
        df[column] = stripped
    _add_log(log, "1", "Extra spaces around values", "Trimmed spaces", changed, "cells")
    return df


def placeholders_to_missing(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Turn ERROR / UNKNOWN / blank into real missing values.
    Why: they look like data but carry no information; as real missing values they are
    ignored by averages and can be repaired later."""
    mask = df.apply(lambda column: column.str.upper().isin(PLACEHOLDERS))
    _add_log(log, "2", "Placeholder text (ERROR / UNKNOWN / blank)",
             "Converted to real missing values", mask.sum().sum(), "cells")
    return df.mask(mask)


# ---------- Step 3: duplicates ----------
def remove_duplicates(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Why: a sale counted twice inflates revenue. Done after trimming so
    'Coffee ' and 'Coffee' rows are recognised as the same sale."""
    before = len(df)
    df = df.drop_duplicates()
    _add_log(log, "3a", "Fully duplicated rows", "Removed (kept first)", before - len(df), "rows")
    before = len(df)
    df = df.drop_duplicates(subset=ID_COL)
    _add_log(log, "3b", "Repeated Transaction ID", "Removed (kept first)", before - len(df), "rows")
    return df


# ---------- Step 4: categories ----------
def standardise_categories(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Make spelling variants one value ('coffee' -> 'Coffee').
    Why: one product split into two names makes every chart wrong.
    The most common spelling of each value wins."""
    changed = 0
    for column in CATEGORY_COLS:
        values = df[column]
        key = values.str.lower()
        winner = values.dropna().groupby(key.dropna()).agg(lambda group: group.value_counts().idxmax())
        mapped = key.map(winner).astype("string")
        changed += int((values.notna() & (mapped != values)).sum())
        df[column] = mapped
    _add_log(log, "4", "Same category spelled differently (case)", "Unified to the most common spelling",
             changed, "cells")
    return df


# ---------- Step 5: numbers ----------
def convert_numbers(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Text -> numbers. Why: text cannot be added or averaged."""
    failed = 0
    for column in NUMERIC_COLS:
        numbers = pd.to_numeric(df[column], errors="coerce").astype("float64")
        failed += int((df[column].notna() & numbers.isna()).sum())
        df[column] = numbers
    _add_log(log, "5", "Non-numeric text in number columns", "Converted to numbers; bad text became missing",
             failed, "cells")
    return df


def remove_impossible_numbers(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """A sale cannot have zero, negative or fractional quantity, or a price/total of zero or less.
    Why: these are entry errors. We blank them (not guess them) so they can be rebuilt safely."""
    rules = {
        "Quantity": (df["Quantity"] <= 0) | (df["Quantity"] % 1 != 0),
        "Price Per Unit": df["Price Per Unit"] <= 0,
        "Total Spent": df["Total Spent"] <= 0,
    }
    count = 0
    for column, bad in rules.items():
        count += int(bad.sum())
        df.loc[bad, column] = float("nan")
    _add_log(log, "6", "Impossible values (quantity <= 0 or fractional, price/total <= 0)",
             "Set to missing for rebuilding", count, "cells")
    return df


def build_price_list(df: pd.DataFrame) -> pd.Series:
    """Menu price of each item, learned from the data.
    An item is included only if 95%+ of its sales share one price (so we never guess)."""
    known = df.dropna(subset=["Item", "Price Per Unit"])
    grouped = known.groupby("Item")["Price Per Unit"]
    common_price = grouped.agg(lambda prices: prices.mode().iloc[0])
    share = grouped.agg(lambda prices: (prices == prices.mode().iloc[0]).mean())
    return common_price[share >= PRICE_LIST_MIN_SHARE]


def rebuild_numbers(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Use the rule Total = Quantity x Price to repair missing numbers.
    Why: a missing value that can be calculated exactly should not be thrown away or filled with 0
    (filling with 0 would silently lower revenue and averages)."""
    # a) Price from the item's menu price
    price_list = build_price_list(df)
    fill_price = df["Price Per Unit"].isna() & df["Item"].isin(price_list.index)
    df.loc[fill_price, "Price Per Unit"] = df.loc[fill_price, "Item"].map(price_list)
    menu_text = ", ".join(f"{item} {price:g}" for item, price in price_list.items())
    _add_log(log, "7a", "Missing price", f"Filled from item menu price ({menu_text})", fill_price.sum(), "cells")

    # b) Total from Quantity x Price (two known inputs beat one possibly wrong total)
    both = df["Quantity"].notna() & df["Price Per Unit"].notna()
    expected = df["Quantity"] * df["Price Per Unit"]
    filled = both & df["Total Spent"].isna()
    corrected = both & df["Total Spent"].notna() & ((df["Total Spent"] - expected).abs() > 0.005)
    df.loc[filled | corrected, "Total Spent"] = expected
    _add_log(log, "7b", "Missing total", "Calculated as Quantity x Price", filled.sum(), "cells")
    _add_log(log, "7c", "Total different from Quantity x Price", "Replaced by Quantity x Price", corrected.sum(), "cells")

    # c) Quantity from Total / Price (only when the answer is a whole number)
    ratio = df["Total Spent"] / df["Price Per Unit"]
    fill_qty = df["Quantity"].isna() & df["Price Per Unit"].notna() & df["Total Spent"].notna() \
        & (ratio >= 1) & ((ratio - ratio.round()).abs() < 1e-9)
    df.loc[fill_qty, "Quantity"] = ratio.round()
    _add_log(log, "7d", "Missing quantity", "Calculated as Total / Price (whole numbers only)", fill_qty.sum(), "cells")

    # d) Price from Total / Quantity
    fill_price2 = df["Price Per Unit"].isna() & df["Quantity"].notna() & df["Total Spent"].notna() \
        & (df["Quantity"] > 0)
    df.loc[fill_price2, "Price Per Unit"] = df["Total Spent"] / df["Quantity"]
    _add_log(log, "7e", "Missing price (still)", "Calculated as Total / Quantity", fill_price2.sum(), "cells")
    return df


# ---------- Step 8: dates ----------
def clean_dates(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Why: dates must be real dates to group by month or weekday.
    A sale with an invalid date is KEPT (its revenue is real); the date is left empty and the
    sale is simply left out of month/weekday charts."""
    parsed = pd.to_datetime(df[DATE_COL], errors="coerce", format="mixed")
    _add_log(log, "8a", "Date text that is not a date", "Set to missing",
             (df[DATE_COL].notna() & parsed.isna()).sum(), "cells")
    future = parsed > pd.Timestamp.today().normalize()
    parsed = parsed.mask(future)
    _add_log(log, "8b", "Dates in the future", "Set to missing", future.sum(), "cells")
    df[DATE_COL] = parsed
    _add_log(log, "8c", "Sales with no valid date", "Kept; excluded from month/weekday charts only",
             parsed.isna().sum(), "rows")
    return df


# ---------- Step 9: remaining categories ----------
def label_unknown_categories(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Why: deleting rows with an unknown item/payment/location would delete real revenue.
    One consistent label 'Unknown' keeps the sale and keeps charts honest."""
    count = 0
    for column in CATEGORY_COLS:
        count += int(df[column].isna().sum())
        df[column] = df[column].fillna(UNKNOWN_LABEL)
    _add_log(log, "9", "Missing item / payment method / location", f"Labelled '{UNKNOWN_LABEL}'", count, "cells")
    return df


# ---------- Main function ----------
def clean_cafe_sales(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full pipeline. Returns (clean_df, cleaning_log_df)."""
    log: list = []
    df = raw_df.copy()
    df.columns = df.columns.str.strip()

    df = trim_text(df, log)
    df = placeholders_to_missing(df, log)
    df = remove_duplicates(df, log)
    df = standardise_categories(df, log)
    df = convert_numbers(df, log)
    df = remove_impossible_numbers(df, log)
    df = rebuild_numbers(df, log)
    df = clean_dates(df, log)
    df = label_unknown_categories(df, log)

    df["Quantity"] = df["Quantity"].astype("Int64")  # whole numbers, may stay empty
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    return df, pd.DataFrame(log)


# ---------- Verification ----------
def validate_clean_data(df: pd.DataFrame) -> None:
    """Raises AssertionError with a clear message if the cleaned data breaks a rule."""
    assert not df[ID_COL].duplicated().any(), "Duplicate Transaction IDs remain"
    assert df[DATE_COL].dropna().max() <= pd.Timestamp.today(), "Future dates remain"
    for column in CATEGORY_COLS:
        assert not df[column].str.upper().isin(["ERROR", ""]).any(), f"Placeholders remain in {column}"
        assert df[column].notna().all(), f"Missing values remain in {column}"
    assert (df["Quantity"].dropna() > 0).all(), "Quantity <= 0 remains"
    assert (df["Price Per Unit"].dropna() > 0).all(), "Price <= 0 remains"
    assert (df["Total Spent"].dropna() > 0).all(), "Total <= 0 remains"
    both = df["Quantity"].notna() & df["Price Per Unit"].notna() & df["Total Spent"].notna()
    gap = (df.loc[both, "Total Spent"] - df.loc[both, "Quantity"].astype("float64") * df.loc[both, "Price Per Unit"]).abs()
    assert (gap < 0.01).all(), "Total differs from Quantity x Price in some rows"
    print("All validation checks passed.")
