"""Charts for the cafe sales project: one set of definitions, two renderers.

    from src.charts import load_features, build_all_charts, to_matplotlib, to_plotly

    charts = build_all_charts(load_features("data/processed/cafe_sales_features.csv"))
    fig = to_matplotlib(charts[0])   # clean static image for reports
    fig = to_plotly(charts[0])       # interactive chart for the dashboard

Each chart is a small ChartData object (title, data, one-line takeaway), so the report
and the dashboard always show the same numbers.

Design rules: one message per chart, title + takeaway on top, labelled axes, bars start at zero,
one colour palette, no 3D, no pie charts, no clutter.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import pandas as pd

from src.features import BASKET_LABELS, WEEKDAY_ORDER, MONTH_ORDER

# ---------- Palette (hex codes) ----------
PRIMARY = "#8B5A2B"    # brown: main series and highlights
SECONDARY = "#D9A066"  # light brown: other bars
ACCENT = "#4F6D7A"     # slate blue: second series, key points
TEXT = "#2B2B2B"
MUTED = "#6B6B6B"
GRID = "#E6E1DA"
SERIES_COLORS = [PRIMARY, SECONDARY, ACCENT, "#9C9C9C"]
HEAT_LOW = "#FBF1E3"

NOISE_PERCENT = 10  # differences smaller than this are called "even", not a pattern
NOISE_POINTS = 5


@dataclass
class ChartData:
    key: str                 # file name, e.g. "revenue_by_item"
    title: str
    kind: str                # barh, bar, line, hist, box, heatmap, grouped_bar
    data: object
    takeaway: str            # one-line insight shown under the title
    x_label: str = ""
    y_label: str = ""
    highlight: list = field(default_factory=list)
    fmt: str = ",.0f"        # number format for labels
    suffix: str = ""
    extra: dict = field(default_factory=dict)


# ---------- Loading ----------
def load_features(path) -> pd.DataFrame:
    """Read cafe_sales_features.csv and restore column types that a CSV forgets."""
    df = pd.read_csv(path, parse_dates=["Transaction Date"], dtype={"Quantity": "Int64"})
    df["Weekday"] = pd.Categorical(df["Weekday"], categories=WEEKDAY_ORDER, ordered=True)
    df["Month Name"] = pd.Categorical(df["Month Name"], categories=MONTH_ORDER, ordered=True)
    for flag in ["Is Weekend", "Is Takeaway", "Is Cashless", "Is Complete Record"]:
        df[flag] = df[flag].astype("boolean")
    return df


def _sales(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["Total Spent"].notna()]


def _gap(high: float, low: float) -> float:
    return (high / low - 1) * 100 if low else float("inf")


# ---------- Chart definitions ----------
def revenue_by_item(df):
    sales = _sales(df)
    sales = sales[sales["Item"] != "Unknown"]
    table = sales.groupby("Item")["Total Spent"].sum().sort_values(ascending=False)
    if len(table) < 2:
        return None
    share = table / table.sum() * 100
    top, bottom = table.index[0], table.index[-1]
    text = f"{top} earns the most ({share[top]:.0f}% of item revenue) and {bottom} the least ({share[bottom]:.0f}%)."
    return ChartData("revenue_by_item", "Revenue by item", "barh", table, text,
                     x_label="Revenue", highlight=[top])


def revenue_by_group(df):
    sales = _sales(df)
    sales = sales[sales["Item Category"] != "Unknown"]
    revenue = sales.groupby("Item Category")["Total Spent"].sum().sort_values(ascending=False)
    if revenue.empty:
        return None
    share = revenue / revenue.sum() * 100
    top = share.index[0]
    return ChartData("revenue_by_group", "Share of revenue by product group", "barh", share,
                     f"{top} is the biggest product group with {share[top]:.0f}% of revenue.",
                     x_label="% of revenue", highlight=[top], fmt=".1f", suffix="%")


def average_sale_by_item(df):
    sales = _sales(df)
    sales = sales[sales["Item"] != "Unknown"]
    table = sales.groupby("Item")["Total Spent"].mean().sort_values(ascending=False)
    if len(table) < 2:
        return None
    high, low = table.index[0], table.index[-1]
    text = f"{high} has the highest average sale ({table[high]:.2f}) and {low} the lowest ({table[low]:.2f})."
    return ChartData("average_sale_by_item", "Average sale by item", "barh", table, text,
                     x_label="Average sale", highlight=[high], fmt=".2f")


def monthly_revenue(df):
    dated = _sales(df)
    dated = dated[dated["Transaction Date"].notna()]
    table = dated.groupby("Year-Month")["Total Spent"].sum().sort_index()
    if len(table) < 2:
        return None
    best, worst = table.idxmax(), table.idxmin()
    gap = _gap(table[best], table[worst])
    if gap < NOISE_PERCENT:
        text = f"Revenue is steady: the best month ({best}) is only {gap:.0f}% above the weakest ({worst})."
        highlight = []
    else:
        text = f"{best} is the best month and {worst} the weakest; the best month earns {gap:.0f}% more."
        highlight = [best, worst]
    return ChartData("monthly_revenue", "Monthly revenue", "line", table, text,
                     x_label="Month", y_label="Revenue", highlight=highlight)


def weekday_revenue(df):
    dated = _sales(df)
    dated = dated[dated["Transaction Date"].notna()]
    daily = dated.groupby("Transaction Date")["Total Spent"].sum().reset_index()
    daily["Weekday"] = pd.Categorical(daily["Transaction Date"].dt.day_name(), categories=WEEKDAY_ORDER, ordered=True)
    table = daily.groupby("Weekday", observed=True)["Total Spent"].mean()
    if len(table) < 2:
        return None
    table.index = table.index.astype(str)
    busiest, quietest = table.idxmax(), table.idxmin()
    gap = _gap(table[busiest], table[quietest])
    if gap < NOISE_PERCENT:
        text = f"Sales are even across the week: {busiest}, the busiest day, is only {gap:.0f}% above {quietest}."
        highlight = []
    else:
        text = f"{busiest} is the busiest day and {quietest} the quietest ({gap:.0f}% lower)."
        highlight = [busiest]
    return ChartData("weekday_revenue", "Average revenue per day, by weekday", "bar", table, text,
                     y_label="Average daily revenue", highlight=highlight)


def payment_share(df):
    known = _sales(df)
    known = known[known["Payment Method"] != "Unknown"]
    counts = known["Payment Method"].value_counts()
    if counts.empty:
        return None
    share = counts / counts.sum() * 100
    cashless = known["Is Cashless"].astype(float).mean() * 100
    if share.max() - share.min() < NOISE_POINTS:
        text = f"Payment methods are used almost equally; {cashless:.0f}% of customers pay cashless."
        highlight = []
    else:
        text = f"{share.index[0]} is the most used ({share.iloc[0]:.0f}% of sales); {cashless:.0f}% pay cashless."
        highlight = [share.index[0]]
    return ChartData("payment_share", "Share of sales by payment method", "bar", share, text,
                     y_label="% of sales", highlight=highlight, fmt=".1f", suffix="%")


def location_by_group(df):
    known = _sales(df)
    known = known[(known["Location"] != "Unknown") & (known["Item Category"] != "Unknown")]
    table = known.pivot_table(index="Item Category", columns="Location", values="Total Spent", aggfunc="sum").fillna(0)
    if table.empty or table.shape[1] < 2:
        return None
    totals = table.sum().sort_values(ascending=False)
    lead, other = totals.index[0], totals.index[-1]
    gap = _gap(totals[lead], totals[other])
    if gap < NOISE_POINTS:
        text = f"In-store and takeaway are about equal in revenue ({lead} leads by only {gap:.1f}%)."
    else:
        text = f"{lead} earns {gap:.0f}% more revenue than {other}."
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    return ChartData("location_by_group", "Revenue by product group and location", "grouped_bar", table, text,
                     y_label="Revenue")


def sale_size(df):
    values = _sales(df)["Total Spent"].astype(float)
    if values.empty:
        return None
    median, mean = values.median(), values.mean()
    tail = ", pulled up by a few larger orders" if mean > median * 1.05 else ""
    text = f"Half of all sales are {median:.2f} or less; the average is {mean:.2f}{tail}."
    return ChartData("sale_size", "How big is a typical sale?", "hist", values, text,
                     x_label="Total spent per sale", y_label="Number of sales",
                     extra={"median": median, "bins": 20})


def basket_box(df):
    sales = _sales(df)
    sales = sales[sales["Basket Size"] != "Unknown"]
    groups = [g for g in BASKET_LABELS if (sales["Basket Size"] == g).any()]
    if len(groups) < 2:
        return None
    arrays = [sales.loc[sales["Basket Size"] == g, "Total Spent"].astype(float).to_numpy() for g in groups]
    first, last = pd.Series(arrays[0]).median(), pd.Series(arrays[-1]).median()
    text = f"The typical sale rises from {first:.2f} for {groups[0]} to {last:.2f} for {groups[-1]}."
    return ChartData("basket_box", "Sale size by basket size", "box", {"groups": groups, "values": arrays}, text,
                     x_label="Units in the sale", y_label="Total spent per sale")


def item_weekday_heatmap(df):
    dated = _sales(df)
    dated = dated[dated["Transaction Date"].notna() & (dated["Item"] != "Unknown")]
    table = dated.pivot_table(index="Item", columns="Weekday", values="Total Spent", aggfunc="sum", observed=False)
    table = table.dropna(axis=1, how="all").fillna(0)
    if table.empty:
        return None
    table.columns = [str(c) for c in table.columns]
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    item, day = table.stack().idxmax()
    text = f"The strongest single combination is {item} on {day} ({table.stack().max():,.0f} revenue)."
    return ChartData("item_weekday_heatmap", "Revenue by item and weekday", "heatmap", table, text)


def data_completeness(df):
    unknown = pd.Series({
        "Payment Method": (df["Payment Method"] == "Unknown").mean(),
        "Location": (df["Location"] == "Unknown").mean(),
        "Transaction Date": df["Transaction Date"].isna().mean(),
        "Item": (df["Item"] == "Unknown").mean(),
        "Total Spent": df["Total Spent"].isna().mean(),
    }).mul(100).sort_values(ascending=False)
    complete = df["Is Complete Record"].astype(float).mean() * 100
    text = f"Only {complete:.0f}% of sales are fully complete; {unknown.index[0]} is the weakest field."
    return ChartData("data_completeness", "How reliable is the data?", "barh", unknown, text,
                     x_label="% of sales where the value is not known", highlight=[unknown.index[0]],
                     fmt=".1f", suffix="%")


BUILDERS = [revenue_by_item, revenue_by_group, average_sale_by_item, monthly_revenue, weekday_revenue,
            payment_share, location_by_group, sale_size, basket_box, item_weekday_heatmap, data_completeness]


def build_all_charts(df: pd.DataFrame) -> list:
    """Build every chart for this data. Charts that cannot be built (too little data) are skipped."""
    charts = [builder(df) for builder in BUILDERS]
    return [chart for chart in charts if chart is not None]


# ---------- Renderer 1: Matplotlib (static images for reports) ----------
def _label(value: float, chart: ChartData) -> str:
    return f"{value:{chart.fmt}}{chart.suffix}"


def _bar_colors(labels, chart: ChartData) -> list:
    if not chart.highlight:
        return [PRIMARY] * len(labels)
    return [PRIMARY if label in chart.highlight else SECONDARY for label in labels]


def to_matplotlib(chart: ChartData):
    """Return a clean Matplotlib figure with title, takeaway and labelled axes."""
    import matplotlib.pyplot as plt

    style = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10, 5.6))
        data, kind = chart.data, chart.kind

        if kind in ("barh", "bar"):
            labels, values = [str(i) for i in data.index], [float(v) for v in data.values]
            colors = _bar_colors(labels, chart)
            if kind == "barh":
                positions = list(range(len(labels)))[::-1]  # first item on top
                bars = ax.barh(positions, values, color=colors)
                ax.set_yticks(positions, labels)
                ax.set_xlim(0, max(values) * 1.15)
                ax.grid(axis="x", color=GRID)
            else:
                bars = ax.bar(labels, values, color=colors)
                ax.set_ylim(0, max(values) * 1.15)
                ax.grid(axis="y", color=GRID)
            ax.bar_label(bars, labels=[_label(v, chart) for v in values], padding=4)

        elif kind == "line":
            labels, values = [str(i) for i in data.index], [float(v) for v in data.values]
            ax.plot(labels, values, color=PRIMARY, linewidth=2.4, marker="o")
            for label in chart.highlight:
                value = values[labels.index(label)]
                ax.scatter([label], [value], s=130, color=ACCENT, zorder=3)
                ax.annotate(f"{value:,.0f}", (label, value), textcoords="offset points", xytext=(0, 10), ha="center")
            ax.set_ylim(0, max(values) * 1.18)
            ax.grid(axis="y", color=GRID)
            if len(labels) > 8:
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        elif kind == "hist":
            ax.hist(data, bins=chart.extra.get("bins", 20), color=SECONDARY, edgecolor="white")
            median = chart.extra["median"]
            ax.axvline(median, color=PRIMARY, linestyle="--", linewidth=2)
            ax.annotate(f"Median {median:,.2f}", (median, ax.get_ylim()[1] * 0.95), xytext=(6, 0),
                        textcoords="offset points", color=PRIMARY, fontweight="bold", va="top")
            ax.grid(axis="y", color=GRID)

        elif kind == "box":
            box = ax.boxplot(data["values"], patch_artist=True, showfliers=False,
                             medianprops={"color": PRIMARY, "linewidth": 2.5})
            for patch in box["boxes"]:
                patch.set(facecolor=SECONDARY, edgecolor=PRIMARY)
            ax.set_xticks(range(1, len(data["groups"]) + 1), data["groups"])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID)

        elif kind == "heatmap":
            image = ax.imshow(data.values, cmap="YlOrBr", aspect="auto")
            ax.set_xticks(range(data.shape[1]), [c[:3] for c in data.columns])
            ax.set_yticks(range(data.shape[0]), list(data.index))
            peak = data.values.max()
            for row in range(data.shape[0]):
                for col in range(data.shape[1]):
                    value = data.values[row, col]
                    ax.text(col, row, f"{value:,.0f}", ha="center", va="center", fontsize=8.5,
                            color="white" if value > peak * 0.6 else TEXT)
            ax.spines[["left", "bottom"]].set_visible(False)
            fig.colorbar(image, ax=ax, label="Revenue", shrink=0.85)

        elif kind == "grouped_bar":
            data.plot(kind="bar", ax=ax, color=SERIES_COLORS[: data.shape[1]], width=0.8, edgecolor="white", rot=0)
            ax.legend(title=data.columns.name, frameon=False)
            ax.grid(axis="y", color=GRID)

        # Thousands separators on the value axis (2,000 instead of 2000)
        from matplotlib.ticker import FuncFormatter
        thousands = FuncFormatter(lambda value, _: f"{value:,.10g}")
        if kind == "barh":
            ax.xaxis.set_major_formatter(thousands)
        elif kind in ("bar", "line", "hist", "box", "grouped_bar"):
            ax.yaxis.set_major_formatter(thousands)

        ax.set_axisbelow(True)
        ax.set_xlabel(chart.x_label)
        ax.set_ylabel(chart.y_label)
        wrapped = textwrap.fill(chart.takeaway, 105)
        lines = wrapped.count("\n") + 1
        ax.set_title(chart.title, loc="left", fontsize=15, fontweight="bold", pad=18 + 15 * lines)
        ax.text(0, 1.015, wrapped, transform=ax.transAxes, fontsize=10.5, color=MUTED, va="bottom")
        fig.patch.set_facecolor("white")
        fig.tight_layout()
    return fig


# ---------- Renderer 2: Plotly (interactive, for the dashboard) ----------
DARK = {"primary": "#F4A261", "secondary": "#B9824A", "accent": "#7FC8D6", "text": "#F2F2F2",
        "muted": "#A8A8A8", "grid": "#3C3C3C", "heat_low": "#3A332C", "template": "plotly_dark",
        "series": ["#F4A261", "#FAD2A5", "#7FC8D6", "#8C8C8C"]}
LIGHT = {"primary": PRIMARY, "secondary": SECONDARY, "accent": ACCENT, "text": TEXT,
         "muted": MUTED, "grid": GRID, "heat_low": HEAT_LOW, "template": "plotly_white",
         "series": SERIES_COLORS}


def to_plotly(chart: ChartData, dark: bool = False, donut: bool = False):
    """Return an interactive Plotly figure with the same title, takeaway and numbers.

    dark=True uses the dark dashboard colours. donut=True draws bar-type charts as a donut.
    """
    import plotly.graph_objects as go

    pal = DARK if dark else LIGHT
    fig = go.Figure()
    data, kind = chart.data, chart.kind
    show_legend = False
    is_donut = False

    if kind in ("barh", "bar"):
        labels, values = [str(i) for i in data.index], [float(v) for v in data.values]
        texts = [_label(v, chart) for v in values]
        if not chart.highlight:
            colors = [pal["primary"]] * len(labels)
        else:
            colors = [pal["primary"] if label in chart.highlight else pal["secondary"] for label in labels]
        if donut:
            is_donut = True
            fig.add_trace(go.Pie(labels=labels, values=values, hole=0.55, sort=False,
                                 marker=dict(colors=(pal["series"] + [pal["secondary"], "#6E6E6E"] * 3)[:len(labels)],
                                             line=dict(color="#262626" if dark else "white", width=2)),
                                 textinfo="label+percent", textposition="outside",
                                 hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>"))
            show_legend = False
        elif kind == "barh":
            fig.add_trace(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, text=texts,
                                 textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")  # first item on top
        else:
            fig.add_trace(go.Bar(x=labels, y=values, marker_color=colors, text=texts, textposition="outside",
                                 cliponaxis=False, hovertemplate="%{x}: %{text}<extra></extra>"))

    elif kind == "line":
        labels, values = [str(i) for i in data.index], [float(v) for v in data.values]
        sizes = [13 if label in chart.highlight else 7 for label in labels]
        colors = [pal["accent"] if label in chart.highlight else pal["primary"] for label in labels]
        fig.add_trace(go.Scatter(x=labels, y=values, mode="lines+markers", line=dict(color=pal["primary"], width=3),
                                 marker=dict(size=sizes, color=colors), hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(rangemode="tozero")

    elif kind == "hist":
        fig.add_trace(go.Histogram(x=[float(v) for v in data], nbinsx=chart.extra.get("bins", 20),
                                   marker=dict(color=pal["secondary"], line=dict(color="#262626" if dark else "white", width=1))))
        fig.add_vline(x=chart.extra["median"], line_dash="dash", line_color=pal["primary"],
                      annotation_text=f"Median {chart.extra['median']:,.2f}")

    elif kind == "box":
        for group, values in zip(data["groups"], data["values"]):
            fig.add_trace(go.Box(y=[float(v) for v in values], name=group, boxpoints=False,
                                 marker_color=pal["primary"], fillcolor=pal["secondary"], line=dict(color=pal["primary"])))
        fig.update_yaxes(rangemode="tozero")

    elif kind == "heatmap":
        fig.add_trace(go.Heatmap(z=data.values.tolist(), x=list(data.columns), y=list(data.index),
                                 colorscale=[[0, pal["heat_low"]], [1, pal["primary"]]], texttemplate="%{z:,.0f}",
                                 colorbar=dict(title="Revenue")))
        fig.update_yaxes(autorange="reversed")

    elif kind == "grouped_bar":
        for number, column in enumerate(data.columns):
            fig.add_trace(go.Bar(name=str(column), x=[str(i) for i in data.index],
                                 y=[float(v) for v in data[column]], marker_color=pal["series"][number % 4]))
        fig.update_layout(barmode="group")
        show_legend = True

    subtitle = "<br>".join(textwrap.wrap(chart.takeaway, 100))
    fig.update_layout(
        title=dict(text=f"<b>{chart.title}</b><br><sup><span style='font-weight:normal'>{subtitle}</span></sup>",
                   x=0, xanchor="left"),
        template=pal["template"], font=dict(family="Arial, sans-serif", size=13, color=pal["text"]),
        xaxis_title=None if is_donut else chart.x_label, yaxis_title=None if is_donut else chart.y_label,
        showlegend=show_legend, legend=dict(orientation="h", y=-0.2),
        margin=dict(t=110, l=70, r=50, b=70), height=470,
    )
    if dark:
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(gridcolor=pal["grid"], zerolinecolor=pal["grid"])
        fig.update_yaxes(gridcolor=pal["grid"], zerolinecolor=pal["grid"])
    return fig
