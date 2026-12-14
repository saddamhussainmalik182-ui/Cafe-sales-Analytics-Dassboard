"""Turns the analysis into plain-English insights and recommendations for a non-technical client.

    from src.insights import compute_facts, build_insights, build_recommendations, render_reports

    facts = compute_facts(features_df)
    insights = build_insights(facts)
    recommendations = build_recommendations(facts)
    executive_summary, full_report = render_reports(facts, insights, recommendations)

Every sentence is written from the data, so the report always matches the numbers.
Rules: no jargon, no invented numbers, no promises. Small differences are called "even", not a trend.
Anything shown as "illustrative" is a what-if with its assumption written next to it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

NOISE_PERCENT = 10   # month/weekday gaps below this are "even"
NOISE_POINTS = 5     # channel gaps below this are "about equal"
UPSELL_SCENARIO = 0.10  # illustrative: 1 in 10 single-unit customers adds one more unit


@dataclass
class Insight:
    title: str
    evidence: str   # what the data shows
    meaning: str    # what it means for the business


@dataclass
class Recommendation:
    priority: str   # High / Medium / Low
    action: str
    why: str
    benefit: str
    measure: str


def _gap(high: float, low: float) -> float:
    return (high / low - 1) * 100 if low else float("inf")


# ---------- 1. Facts ----------
def compute_facts(df: pd.DataFrame) -> dict:
    """Collect every number the report needs. Missing groups simply stay out of the dictionary."""
    facts: dict = {"records": len(df)}
    sales = df[df["Total Spent"].notna()]
    dated = sales[sales["Transaction Date"].notna()]
    facts.update(sales=len(sales), revenue=sales["Total Spent"].sum(),
                 avg_sale=sales["Total Spent"].mean(), median_sale=sales["Total Spent"].median())
    if not dated.empty:
        facts.update(start=dated["Transaction Date"].min(), end=dated["Transaction Date"].max())

    # Items
    items = sales[sales["Item"] != "Unknown"]
    revenue = items.groupby("Item")["Total Spent"].sum().sort_values(ascending=False)
    if len(revenue) >= 3:
        share = revenue / revenue.sum() * 100
        equal_share = 100 / len(share)
        facts.update(n_items=len(share), top_item=share.index[0], top_share=share.iloc[0],
                     top3_share=share.iloc[:3].sum(), equal_share=equal_share,
                     low_items=[item for item, value in share.items() if value < equal_share * 0.5],
                     second_item=share.index[1])

    # Basket size (units per sale)
    baskets = sales[sales["Basket Size"] != "Unknown"]
    if not baskets.empty:
        single = baskets["Basket Size"] == "1 unit"
        if single.any() and (~single).any():
            basket_revenue = baskets["Total Spent"].sum()
            avg_single = baskets.loc[single, "Total Spent"].mean()
            facts.update(
                single_share_sales=single.mean() * 100,
                single_share_revenue=baskets.loc[single, "Total Spent"].sum() / basket_revenue * 100,
                avg_single=avg_single, avg_multi=baskets.loc[~single, "Total Spent"].mean(),
                upsell_uplift=UPSELL_SCENARIO * single.sum() * avg_single / basket_revenue * 100,
            )

    # Time
    monthly = dated.groupby("Year-Month")["Total Spent"].sum()
    if len(monthly) >= 2:
        facts.update(best_month=monthly.idxmax(), worst_month=monthly.idxmin(),
                     month_gap=_gap(monthly.max(), monthly.min()))
    daily = dated.groupby("Transaction Date")["Total Spent"].sum().reset_index()
    if not daily.empty:
        daily["Weekday"] = daily["Transaction Date"].dt.day_name()
        by_day = daily.groupby("Weekday")["Total Spent"].mean()
        if len(by_day) >= 2:
            facts.update(busiest_day=by_day.idxmax(), quietest_day=by_day.idxmin(),
                         day_gap=_gap(by_day.max(), by_day.min()))

    # Payment and location
    paid = sales[sales["Payment Method"] != "Unknown"]
    if not paid.empty:
        share = paid["Payment Method"].value_counts(normalize=True) * 100
        facts.update(top_method=share.index[0], top_method_share=share.iloc[0],
                     method_spread=share.max() - share.min(), cashless=paid["Is Cashless"].astype(float).mean() * 100)
    placed = sales[sales["Location"] != "Unknown"]
    by_place = placed.groupby("Location")["Total Spent"].agg(["sum", "mean"]) if not placed.empty else pd.DataFrame()
    if len(by_place) >= 2:
        by_place = by_place.sort_values("sum", ascending=False)
        facts.update(lead_place=by_place.index[0], other_place=by_place.index[-1],
                     place_gap=_gap(by_place["sum"].iloc[0], by_place["sum"].iloc[-1]))

    # Data quality
    unknown = pd.Series({
        "payment method": (df["Payment Method"] == "Unknown").mean(),
        "location": (df["Location"] == "Unknown").mean(),
        "date": df["Transaction Date"].isna().mean(),
        "item": (df["Item"] == "Unknown").mean(),
        "total": df["Total Spent"].isna().mean(),
    }).mul(100).sort_values(ascending=False)
    facts.update(complete_share=df["Is Complete Record"].astype(float).mean() * 100,
                 worst_field=unknown.index[0], worst_field_pct=unknown.iloc[0])
    return facts


# ---------- 2. Insights ----------
def build_insights(f: dict) -> list:
    insights = []

    if "top_item" in f:
        if f["top_share"] < 1.5 * f["equal_share"]:
            insights.append(Insight(
                "Revenue is spread across the menu",
                f"The top item ({f['top_item']}) brings {f['top_share']:.0f}% of item revenue and the top 3 bring "
                f"{f['top3_share']:.0f}%, across {f['n_items']} items.",
                "No single item is critical, so menu changes carry little risk. Items still earn different amounts, "
                "so use the ranking to decide what to promote."))
        else:
            insights.append(Insight(
                "A few items carry the business",
                f"{f['top_item']} alone brings {f['top_share']:.0f}% of item revenue, and the top 3 items bring "
                f"{f['top3_share']:.0f}%.",
                "Keeping these items in stock, well made and easy to see matters more than any other menu decision."))

    if "single_share_sales" in f:
        if f["single_share_sales"] >= 25:
            insights.append(Insight(
                "Most customers buy one unit, which leaves room to upsell",
                f"{f['single_share_sales']:.0f}% of sales are for a single unit but they bring only "
                f"{f['single_share_revenue']:.0f}% of revenue. A single-unit sale averages {f['avg_single']:.2f}; "
                f"a larger sale averages {f['avg_multi']:.2f}.",
                "Encouraging a second item is the most direct way to grow revenue from customers you already have."))
        else:
            insights.append(Insight(
                "Customers already buy in multiples",
                f"Only {f['single_share_sales']:.0f}% of sales are single-unit, and they bring "
                f"{f['single_share_revenue']:.0f}% of revenue.",
                "The upsell opportunity at the till is small; growth is more likely to come from more customers."))

    if "month_gap" in f and "day_gap" in f:
        month_text = (f"Monthly revenue is steady (the best month, {f['best_month']}, is only {f['month_gap']:.0f}% above the weakest)"
                      if f["month_gap"] < NOISE_PERCENT else
                      f"Revenue moves with the calendar: {f['best_month']} is {f['month_gap']:.0f}% above {f['worst_month']}")
        day_text = (f"sales are even across the week ({f['busiest_day']} is only {f['day_gap']:.0f}% above {f['quietest_day']})"
                    if f["day_gap"] < NOISE_PERCENT else
                    f"{f['busiest_day']} is the busiest day, {f['day_gap']:.0f}% above {f['quietest_day']}")
        steady = f["month_gap"] < NOISE_PERCENT and f["day_gap"] < NOISE_PERCENT
        insights.append(Insight(
            "Demand is steady through the year and week" if steady else "Demand follows a pattern in time",
            f"{month_text}; {day_text}.",
            "There is no strong seasonal or weekday pattern to plan around, so staffing and stock can stay level."
            if steady else
            "Stock, staffing and promotions can be planned around the busy and quiet periods. With only one period of data, "
            "confirm that the pattern repeats before making large commitments."))

    if "cashless" in f:
        pay_text = (f"{f['cashless']:.0f}% of customers pay by card or digital wallet"
                    + ("; the three payment methods are used almost equally" if f["method_spread"] < NOISE_POINTS
                       else f"; {f['top_method']} is the most used ({f['top_method_share']:.0f}% of sales)"))
        if "place_gap" in f:
            place_text = (f"In-store and takeaway earn about the same ({f['lead_place']} leads by only {f['place_gap']:.1f}%)"
                          if f["place_gap"] < NOISE_POINTS else
                          f"{f['lead_place']} earns {f['place_gap']:.0f}% more than {f['other_place']}")
        else:
            place_text = "location could not be compared"
        insights.append(Insight(
            "How customers pay and where they buy",
            f"{pay_text}. {place_text}.",
            "Both payment options and both channels matter; none can be ignored."
            if f["method_spread"] < NOISE_POINTS or ("place_gap" in f and f["place_gap"] < NOISE_POINTS) else
            "Investment should follow the dominant payment method and channel."))

    insights.append(Insight(
        "The records are incomplete, so results show known sales only",
        f"Only {f['complete_share']:.0f}% of sales have every key detail recorded. The weakest field is "
        f"{f['worst_field']}, missing in {f['worst_field_pct']:.0f}% of sales.",
        "Every figure here uses the sales where that detail is known. Better record keeping would make the next analysis sharper."))
    return insights


# ---------- 3. Recommendations ----------
def build_recommendations(f: dict) -> list:
    recs = []

    if "top_item" in f:
        balanced = f["top_share"] < 1.5 * f["equal_share"]
        weak = ", ".join(f["low_items"])
        action = (f"Promote {f['top_item']} and {f['second_item']} (the two biggest earners) and keep them always in stock.")
        if f["low_items"]:
            action += f" Review {weak}: reprice, bundle with a best seller, or replace."
        recs.append(Recommendation(
            "Medium" if balanced else "High", action,
            f"{f['top_item']} brings {f['top_share']:.0f}% of item revenue"
            + (f"; {weak} each earn less than half of an equal share ({f['equal_share']:.0f}%)." if f["low_items"] else "."),
            "Likely to protect the revenue of the strongest items and free attention from the weakest. Not guaranteed; test for 4 weeks.",
            "Monthly revenue share of the top items and of the reviewed items."))

    if "single_share_sales" in f and f["single_share_sales"] >= 25:
        recs.append(Recommendation(
            "High" if f["single_share_sales"] >= 40 else "Medium",
            "Offer a simple add-on at the till (for example a drink with a meal, or a second item at a small discount).",
            f"{f['single_share_sales']:.0f}% of sales are single-unit, averaging {f['avg_single']:.2f} against {f['avg_multi']:.2f} for larger sales.",
            f"Illustrative what-if: if {UPSELL_SCENARIO:.0%} of single-unit customers added one more unit at the same price, "
            f"revenue would rise by about {f['upsell_uplift']:.1f}%. This is an assumption, not a forecast.",
            "Share of single-unit sales and average sale per transaction, compared before and after a 4-week trial."))

    if "month_gap" in f and "day_gap" in f:
        if f["month_gap"] >= NOISE_PERCENT:
            action = (f"Plan stock and staff around the calendar: prepare for {f['best_month']} and run a promotion in {f['worst_month']}.")
            why = (f"{f['best_month']} earns {f['month_gap']:.0f}% more than {f['worst_month']}. "
                   "This comes from one period of data, so confirm it repeats before large commitments.")
            benefit = "Better match of stock and staff to demand, and a chance to lift the weakest month."
            measure = "Monthly revenue against the plan; compare with the next year's data."
            priority = "Medium"
        else:
            action = "Keep staffing and stock level through the year; do not build schedules on small weekday or month differences."
            why = (f"Monthly gap is only {f['month_gap']:.0f}% and the weekday gap {f['day_gap']:.0f}%, "
                   "differences this small can be chance.")
            benefit = "Avoids over- or under-staffing based on patterns that may not be real."
            measure = "Monthly revenue against the plan; review again after another year of data."
            priority = "Low"
        recs.append(Recommendation(priority, action, why, benefit, measure))

    if "cashless" in f:
        pay_action = ("Make sure card and wallet payments are fast and reliable at every counter."
                      if f["cashless"] >= 50 else
                      "Keep cash handling efficient and test a small wallet or card incentive to move customers cashless.")
        place_action = ""
        if "place_gap" in f and f["place_gap"] >= NOISE_PERCENT:
            place_action = f" Invest in the {f['lead_place']} experience, which earns {f['place_gap']:.0f}% more than {f['other_place']}."
        elif "place_gap" in f:
            place_action = " Treat in-store and takeaway as equally important."
        recs.append(Recommendation(
            "Medium", pay_action + place_action,
            f"{f['cashless']:.0f}% of customers pay cashless.",
            "Fewer payment failures and queues; spending follows where customers already are.",
            "Share of cashless payments and average time at the till."))

    priority = "High" if f["complete_share"] < 70 else "Medium" if f["complete_share"] < 90 else "Low"
    recs.append(Recommendation(
        priority, "Make item, payment method, location and date required fields in the sales system, and block entries such as 'ERROR' or 'UNKNOWN'.",
        f"Only {f['complete_share']:.0f}% of sales are complete; {f['worst_field']} is missing in {f['worst_field_pct']:.0f}% of sales.",
        "Next year's analysis can cover all sales instead of only the known ones, so decisions rest on firmer ground.",
        "Share of complete records (a reasonable target is 95% or more)."))

    rank = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(recs, key=lambda rec: rank[rec.priority])


# ---------- 4. Reports ----------
def render_reports(f: dict, insights: list, recs: list) -> tuple:
    """Return (executive_summary, full_report) as Markdown text."""
    period = f"{f['start']:%d %b %Y} to {f['end']:%d %b %Y}" if "start" in f else "period not available"
    header = (f"**Period:** {period}  |  **Sales analysed:** {f['sales']:,}  |  "
              f"**Revenue:** {f['revenue']:,.0f}  |  **Average sale:** {f['avg_sale']:.2f}")

    summary = [
        "# Executive Summary: Cafe Sales Analysis", "", header, "",
        "## The big picture",
        f"The cafe earned {f['revenue']:,.0f} from {f['sales']:,} sales with a known amount. "
        f"The average sale is {f['avg_sale']:.2f}, and half of all sales are {f['median_sale']:.2f} or less.", "",
        "## What we found",
    ]
    summary += [f"- **{i.title}.** {i.evidence}" for i in insights[:4]]
    summary += ["", "## What we recommend"]
    summary += [f"{n}. **{r.action}** (priority: {r.priority})" for n, r in enumerate(recs[:3], start=1)]
    summary += ["", "## How reliable are these numbers?",
                f"Only {f['complete_share']:.0f}% of sales are fully recorded, so each result uses the sales where that detail is known. "
                "Treat small differences as even, not as trends."]

    full = ["# Insights and Recommendations: Cafe Sales Analysis", "", header, "", "## Top insights"]
    for number, insight in enumerate(insights, start=1):
        full += [f"### {number}. {insight.title}", f"- **What the data shows:** {insight.evidence}",
                 f"- **What it means:** {insight.meaning}", ""]
    full += ["## Recommendations"]
    for number, rec in enumerate(recs, start=1):
        full += [f"### {number}. {rec.action}", f"- **Priority:** {rec.priority}", f"- **Why:** {rec.why}",
                 f"- **Expected benefit:** {rec.benefit}", f"- **How to measure it:** {rec.measure}", ""]
    full += ["## Notes", "- Amounts are in the currency units of the sales file.",
             "- Figures use only sales where the needed detail is known (see the reliability note in the summary).",
             "- Differences below 10% (months, weekdays) or 5% (channels) are treated as even.",
             "- Any 'illustrative' figure is a what-if with its assumption stated, not a forecast."]
    return "\n".join(summary), "\n".join(full)
