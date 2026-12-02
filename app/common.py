"""Helpers shared by every dashboard page: load the data, the colours, and small chart functions."""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:          # so that "from src import config" works on the server too
    sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

SEGMENTS = list(config.SEGMENT_COLORS)            # Champions ... Lost / One-time
SEGMENT_SCALE = alt.Scale(domain=SEGMENTS, range=list(config.SEGMENT_COLORS.values()))
QUADRANTS = ["Retain now", "Reward loyalty", "Low-cost win-back", "Nurture"]
SEGMENT_ACTIONS = {                           # what notebook 03 suggests for each segment
    "Champions": "recent, frequent and high-spending. Keep them happy: loyalty rewards, early access.",
    "Promising": "bought recently, but only a few orders so far. Help them buy again: welcome or second-order offers.",
    "At-risk": "used to buy several times, but not for months. Win them back before they are lost.",
    "Lost / One-time": "last order long ago, mostly only one. Cheap mass campaigns at most.",
}
ACTIONS = {                                   # what to do with each group
    "Retain now": "Likely to leave, above-median spend if they buy. Contact first.",
    "Reward loyalty": "Likely to stay, above-median spend. Keep them happy.",
    "Low-cost win-back": "Likely to leave, below-median spend. Cheap messages at most.",
    "Nurture": "Likely to stay, below-median spend. Help them buy more.",
}
CHURN, CLV, GREY, INK = (config.COLORS[k] for k in ("churn", "clv", "neutral", "ink"))
REPO_URL = "https://github.com/SalmanSaeed-1/customer-intelligence"


@st.cache_data
def load_customers():
    """One row per customer of the test table (made by app/export_data.py)."""
    return pd.read_parquet(APP_DIR / "data" / "customers.parquet")


@st.cache_data
def load_meta():
    """Dates, churn threshold and value line."""
    return json.loads((APP_DIR / "data" / "meta.json").read_text(encoding="utf-8"))


@st.cache_data
def load_result(name):
    """A result table saved by the notebooks (reports/results/<name>.csv)."""
    return pd.read_csv(config.RESULTS_DIR / f"{name}.csv")


def show_figure(name, caption):
    """A figure saved by the notebooks (reports/figures/<name>.png)."""
    st.image(str(config.FIGURES_DIR / f"{name}.png"), caption=caption, width="stretch")


def day(text):
    """'2011-09-01' -> '1 September 2011'."""
    date = pd.Timestamp(text)
    return f"{date.day} {date:%B %Y}"


def snapshot_note():
    """The sentence every page with scores needs: this is not live data."""
    meta = load_meta()
    st.caption(f"Snapshot of {day(meta['cutoff'])}. The scores use only purchases before that date. "
               f"\"Actual\" outcomes are from {day(meta['cutoff'])} to {day(meta['label_end'])}. Nothing here is live.")


# number formats for the tables
POUNDS, PERCENT, WHOLE = "£{:,.0f}", "{:.0%}", "{:,.0f}"


def show_table(data, columns, config_extra=None, **options):
    """Show `data` as a table. `columns` maps a column name to (heading, number format or None)."""
    formats = {name: fmt for name, (_, fmt) in columns.items() if fmt}
    headings = {name: heading for name, (heading, _) in columns.items()}
    headings.update(config_extra or {})
    st.dataframe(data[list(columns)].style.format(formats, na_rep="–"), hide_index=True, width="stretch",
                 column_config=headings, **options)


def segment_bars(data, value, title, fmt):
    """Horizontal bars, one per segment, with the value written at the end of each bar."""
    base = alt.Chart(data).encode(
        y=alt.Y("segment:N", sort=SEGMENTS, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=None, axis=None, scale=alt.Scale(domain=[0, float(data[value].max()) * 1.25])),
        tooltip=[alt.Tooltip("segment:N", title="Segment"), alt.Tooltip(f"{value}:Q", title=title, format=fmt)],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(color=alt.Color("segment:N", scale=SEGMENT_SCALE, legend=None))
    labels = base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=160, title=alt.Title(title, fontSize=13, limit=400))

# ---------------------------------------------------------------------------
# Looks (colours per page; the CSS is in app/style.css)
# ---------------------------------------------------------------------------
SEGMENT_BADGE = {"Champions": "blue", "Promising": "yellow", "At-risk": "red", "Lost / One-time": "gray"}
GROUP_BADGE = {"Retain now": "red", "Reward loyalty": "green", "Low-cost win-back": "orange", "Nurture": "blue"}


def load_style():
    """Add app/style.css to the page (called once in app.py)."""
    st.html(f"<style>{(APP_DIR / 'style.css').read_text(encoding='utf-8')}</style>")


def page_header(accent):
    """A tinted header box in the page's colour (blue, orange, green, violet or red). Write the title into it."""
    return st.container(key=f"hero-{accent}")


def metric_row(accent, name):
    """A row of metric cards with a coloured top edge. `name` must be unique on the page."""
    return st.container(horizontal=True, key=f"accent-{accent}-{name}")
