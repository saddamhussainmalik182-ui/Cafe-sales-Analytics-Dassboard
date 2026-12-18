"""Cafe Sales Dashboard.

Run from the project folder:
    python -m streamlit run app/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent  # works from the repo root or from app/
sys.path.insert(0, str(ROOT))  # lets us import from src/

from src.charts import build_all_charts, load_features, to_plotly
from src.dashboard import (DISPLAY_COLUMNS, compute_kpis, filter_dates, filter_dimensions, kpi_change,
                           previous_window, search_rows)
from src.insights import build_insights, build_recommendations, compute_facts, render_reports

# ---------- Settings ----------
AUTHOR_NAME = "Saddam Hussain"
LINKEDIN_URL = "https://www.linkedin.com/in/saddam-hussain2008"
GITHUB_URL = "https://github.com/saddamhussainmalik182-ui/Cafe-sales-Analytics-Dassboard"
DATA_FILE = ROOT / "data" / "processed" / "cafe_sales_features.csv"
LOGO_FILE = ROOT / "assets" / "logo.png"  # optional
FILTER_KEYS = ["f_dates", "f_undated", "f_category", "f_item", "f_location", "f_payment"]
MIN_SALES_FOR_INSIGHTS = 30

st.set_page_config(page_title="Cafe Sales Dashboard", page_icon="☕", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1350px;}
    .hero {background: linear-gradient(135deg, #F7B26B, #F4A261); border-radius: 16px; padding: 22px 28px;
           margin-bottom: 14px;}
    .hero h1 {color: #2B1A0A; font-size: 2rem; margin: 0; padding: 0; line-height: 1.2;}
    .hero p {color: #4A2E12; margin: 6px 0 0 0; font-size: 0.98rem;}
    div[data-testid="stMetric"] {
        background: #2F2F2F; border: 1px solid #3C3C3C; border-left: 5px solid #F4A261;
        border-radius: 14px; padding: 14px 16px;
    }
    div[data-testid="stMetricValue"] {color: #F4A261;}
    div[data-testid="stPlotlyChart"] {
        background: #2A2A2A; border: 1px solid #3C3C3C; border-radius: 14px; padding: 8px 10px;
    }
    button[data-baseweb="tab"] {font-size: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Data ----------
@st.cache_data(show_spinner="Loading data...")
def load_data(path: str, modified: float) -> pd.DataFrame:
    # `modified` is only here so the cache refreshes when the file changes
    return load_features(path)


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


DONUT_CHARTS = {"revenue_by_group", "payment_share"}  # drawn as donuts


def show_chart(charts: dict, key: str) -> None:
    chart = charts.get(key)
    if chart is None:
        st.info("Not enough data for this chart with the current filters.")
    else:
        figure = to_plotly(chart, dark=True, donut=key in DONUT_CHARTS)
        st.plotly_chart(figure, width="stretch", key=f"chart_{key}", theme=None)


# ---------- Header ----------
if LOGO_FILE.exists():
    st.image(str(LOGO_FILE), width=70)
st.markdown(
    """
    <div class="hero">
      <h1>☕ Welcome to the Cafe Sales Dashboard</h1>
      <p>Sales by item, time, payment method and location. Use the filters on the left.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not DATA_FILE.exists():
    st.error("The data file was not found. Run the notebooks of Stages 3 to 5 first, "
             "so that data/processed/cafe_sales_features.csv exists.")
    st.stop()
try:
    data = load_data(str(DATA_FILE), DATA_FILE.stat().st_mtime)
except Exception as error:
    st.error(f"The data file could not be read: {error}")
    st.stop()
if data.empty:
    st.warning("The data file has no records.")
    st.stop()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
st.sidebar.button("Reset filters", on_click=reset_filters)

dated = data["Transaction Date"].dropna()
first_day, last_day = dated.min().date(), dated.max().date()
picked = st.sidebar.date_input("Date range", value=(first_day, last_day), min_value=first_day,
                               max_value=last_day, key="f_dates")
if isinstance(picked, (tuple, list)) and len(picked) == 2:
    start, end = picked
else:
    start, end = first_day, last_day
    st.sidebar.caption("Pick both a start and an end date.")
include_undated = st.sidebar.checkbox("Include sales without a valid date", value=True, key="f_undated")

categories = sorted(data["Item Category"].dropna().unique())
items = sorted(data["Item"].dropna().unique())
locations = sorted(data["Location"].dropna().unique())
payments = sorted(data["Payment Method"].dropna().unique())
chosen_categories = st.sidebar.multiselect("Product group", categories, default=categories, key="f_category")
chosen_items = st.sidebar.multiselect("Item", items, default=items, key="f_item")
chosen_locations = st.sidebar.multiselect("Location", locations, default=locations, key="f_location")
chosen_payments = st.sidebar.multiselect("Payment method", payments, default=payments, key="f_payment")

base = filter_dimensions(data, chosen_categories, chosen_items, chosen_locations, chosen_payments)
filtered = filter_dates(base, start, end, include_undated)

if filtered.empty:
    st.warning("No sales match these filters. Widen the date range or select more values, or press 'Reset filters'.")
    st.stop()

# ---------- KPI cards ----------
current = compute_kpis(filtered)
dated_now = compute_kpis(filtered[filtered["Transaction Date"].notna()])
previous_start, previous_end = previous_window(start, end)
has_previous = previous_start.date() >= first_day
previous = compute_kpis(filter_dates(base, previous_start, previous_end, False)) if has_previous else None


def change_text(name: str):
    if previous is None:
        return None
    change = kpi_change(dated_now[name], previous[name])
    return None if change is None else f"{change:+.1f}% vs previous period"


k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Revenue", f"{current['revenue']:,.0f}", delta=change_text("revenue"))
k2.metric("Sales", f"{current['sales']:,}", delta=change_text("sales"))
k3.metric("Average sale", f"{current['avg_sale']:,.2f}", delta=change_text("avg_sale"))
k4.metric("Units sold", f"{current['units']:,}")
k5.metric("Complete records", f"{current['complete_share']:.0f}%")
st.caption(
    f"{start:%d %b %Y} to {end:%d %b %Y}. Revenue counts the {current['known_totals']:,} of {current['sales']:,} sales with a known amount. "
    + ("Changes compare with the previous period of the same length."
       if previous is not None else "Choose a shorter date range to see changes versus the previous period.")
)

charts = {chart.key: chart for chart in build_all_charts(filtered)}

# ---------- Tabs ----------
overview_tab, trends_tab, deep_tab, explorer_tab, insights_tab = st.tabs(
    ["Overview", "Trends", "Deep dive", "Data explorer", "Insights"])

with overview_tab:
    left, right = st.columns(2)
    with left:
        show_chart(charts, "revenue_by_item")
        show_chart(charts, "average_sale_by_item")
    with right:
        show_chart(charts, "revenue_by_group")
        show_chart(charts, "sale_size")

with trends_tab:
    show_chart(charts, "monthly_revenue")
    left, right = st.columns(2)
    with left:
        show_chart(charts, "weekday_revenue")
    with right:
        show_chart(charts, "item_weekday_heatmap")

with deep_tab:
    left, right = st.columns(2)
    with left:
        show_chart(charts, "payment_share")
        show_chart(charts, "basket_box")
    with right:
        show_chart(charts, "location_by_group")
        show_chart(charts, "data_completeness")

with explorer_tab:
    search_text = st.text_input("Search by item, group, payment method, location or transaction ID",
                                placeholder="for example: coffee, cash, TXN_123", key="f_search")
    found = search_rows(filtered, search_text)
    table = found[DISPLAY_COLUMNS].copy()
    table["Transaction Date"] = table["Transaction Date"].dt.strftime("%Y-%m-%d")
    st.write(f"{len(found):,} sales found. Showing the first {min(len(found), 1000):,}.")
    if found.empty:
        st.info("No sales match this search.")
    else:
        st.dataframe(table.head(1000), hide_index=True, width="stretch")
    st.download_button("Download filtered data (CSV)", data=found.to_csv(index=False).encode("utf-8"),
                       file_name="cafe_sales_filtered.csv", mime="text/csv")

with insights_tab:
    if current["known_totals"] < MIN_SALES_FOR_INSIGHTS:
        st.info(f"Too few sales ({current['known_totals']}) for reliable insights. Widen the filters (at least {MIN_SALES_FOR_INSIGHTS}).")
    else:
        try:
            facts = compute_facts(filtered)
            insights = build_insights(facts)
            recommendations = build_recommendations(facts)
            summary, full_report = render_reports(facts, insights, recommendations)
        except Exception as error:
            st.error(f"The insights could not be built for this selection: {error}")
        else:
            st.caption("Written automatically from the sales currently selected. Small differences are treated as even.")
            st.subheader("Top insights")
            for number, insight in enumerate(insights, start=1):
                with st.container(border=True):
                    st.markdown(f"**{number}. {insight.title}**")
                    st.write(insight.evidence)
                    st.caption(insight.meaning)
            st.subheader("Recommendations")
            for number, rec in enumerate(recommendations, start=1):
                with st.expander(f"{number}. {rec.action}  ({rec.priority} priority)"):
                    st.markdown(f"**Why:** {rec.why}")
                    st.markdown(f"**Expected benefit:** {rec.benefit}")
                    st.markdown(f"**How to measure it:** {rec.measure}")
            st.download_button("Download report (Markdown)", data=full_report.encode("utf-8"),
                               file_name="insights_and_recommendations.md", mime="text/markdown")

# ---------- Footer ----------
st.divider()
links = [f"[LinkedIn]({LINKEDIN_URL})"] + ([f"[GitHub]({GITHUB_URL})"] if GITHUB_URL else [])
st.caption(f"Built by **{AUTHOR_NAME}**  |  " + "  |  ".join(links)
           + "  |  Data: Kaggle cafe sales dataset, cleaned in this project")
