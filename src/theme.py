"""
Shared dashboard design system for the ML + AI portfolio.

One validated dark palette, one Plotly template and a few layout helpers,
so every project's Streamlit app looks like part of the same product.
The categorical palette was checked for colour-blind separation and
contrast against the card surface (#151b23).
"""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------
# COLOURS
# --------------------------------------------------

PAGE = "#0d1117"
SURFACE = "#151b23"          # cards and chart backgrounds
SURFACE_RAISED = "#1b232d"
BORDER = "rgba(255, 255, 255, 0.08)"
GRID = "#262f3a"
AXIS = "#3a4552"

TEXT = "#eef2f6"
TEXT_MUTED = "#9aa7b4"
TEXT_FAINT = "#6b7886"

# Categorical series colours, always used in this order (never cycled).
# Scatter-type charts should use at most the first three.
SERIES = [
    "#338ced",  # blue
    "#e76624",  # orange
    "#00a888",  # aqua
    "#d28e05",  # yellow
    "#e24d8b",  # magenta
    "#0aac23",  # green
    "#9887ef",  # violet
    "#eb6263",  # red
]

# Status colours: only for good / warning / serious / critical meaning,
# always shown with an icon and a label.
STATUS = {
    "good": "#0aac23",
    "warning": "#fbb315",
    "serious": "#f18a59",
    "critical": "#dc3c3d",
}
STATUS_ICON = {"good": "●", "warning": "▲", "serious": "◆", "critical": "■"}

# Single-hue sequential ramp (light -> dark blue) for magnitudes / heatmaps
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

FONT = 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif'


# --------------------------------------------------
# PLOTLY TEMPLATE
# --------------------------------------------------

def _register_template():
    axis = dict(
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        linecolor=AXIS,
        linewidth=1,
        ticks="",
        tickfont=dict(color=TEXT_MUTED, size=12),
        title=dict(font=dict(color=TEXT_MUTED, size=12)),
        automargin=True,
    )
    template = go.layout.Template(
        layout=dict(
            font=dict(family=FONT, color=TEXT, size=13),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            colorway=SERIES,
            margin=dict(l=16, r=16, t=56, b=16),
            title=dict(font=dict(size=15, color=TEXT), x=0.01, xanchor="left", y=0.96),
            xaxis=axis,
            yaxis=axis,
            legend=dict(
                orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0,
                bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_MUTED, size=12),
                title=dict(text=""),
            ),
            hoverlabel=dict(
                bgcolor=SURFACE_RAISED, bordercolor=AXIS,
                font=dict(family=FONT, color=TEXT, size=12),
            ),
            bargap=0.28,
            colorscale=dict(sequential=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]),
        ),
        data=dict(
            bar=[go.Bar(marker=dict(line=dict(width=0)))],
            scatter=[go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=1.5, color=SURFACE)))],
        ),
    )
    pio.templates["portfolio"] = template
    pio.templates.default = "portfolio"


_register_template()


def show_chart(fig, height=380):
    """Render a Plotly figure with the shared look and no toolbar clutter."""
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# --------------------------------------------------
# PAGE STYLING
# --------------------------------------------------

def inject_css(accent=SERIES[0]):
    """Global CSS: page background, cards, metrics, tabs, sidebar."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp, button, input, textarea, select {{
            font-family: {FONT};
        }}
        .stApp {{
            background:
                radial-gradient(1200px 500px at 85% -10%, {accent}14, transparent 60%),
                {PAGE};
            color: {TEXT};
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px; }}

        h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.02em; font-weight: 650; }}
        p, li, label, .stMarkdown {{ color: #c9d3dc; }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: #0a0e13;
            border-right: 1px solid {BORDER};
        }}
        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
            font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.12em; color: {TEXT_FAINT};
        }}

        /* Metric tiles */
        [data-testid="stMetric"] {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 18px 20px 16px 20px;
            box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px rgba(0,0,0,0.25);
        }}
        [data-testid="stMetricLabel"] p {{
            color: {TEXT_MUTED}; font-size: 0.78rem; font-weight: 500;
            text-transform: uppercase; letter-spacing: 0.08em;
        }}
        [data-testid="stMetricValue"] {{ color: {TEXT}; font-weight: 650; font-size: 1.85rem; }}
        [data-testid="stMetricDelta"] {{
            background: transparent !important; padding: 0 !important; color: {TEXT_MUTED} !important;
        }}
        [data-testid="stMetricDelta"] svg {{ display: none; }}
        [data-testid="stMetricDelta"] div {{ color: {TEXT_MUTED} !important; font-size: 0.82rem; }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 4px; border-bottom: 1px solid {BORDER};
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 44px; padding: 0 18px; border-radius: 10px 10px 0 0;
            color: {TEXT_MUTED}; font-weight: 500;
        }}
        .stTabs [aria-selected="true"] {{ color: {TEXT}; }}
        .stTabs [data-baseweb="tab-highlight"] {{ background-color: {accent}; height: 2px; }}

        /* Charts, tables, inputs */
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
            border: 1px solid {BORDER}; border-radius: 14px; overflow: hidden;
            background: {SURFACE};
        }}
        [data-testid="stForm"], [data-testid="stExpander"] {{
            border: 1px solid {BORDER}; border-radius: 14px; background: {SURFACE};
        }}
        .stButton > button, .stFormSubmitButton > button {{
            border-radius: 10px; font-weight: 600; border: 1px solid {accent};
            background: {accent}; color: #ffffff;
        }}
        .stButton > button:hover, .stFormSubmitButton > button:hover {{
            filter: brightness(1.1); border-color: {accent}; color: #ffffff;
        }}
        hr {{ border-color: {BORDER}; }}

        /* Custom components */
        .hero {{
            position: relative; overflow: hidden;
            padding: 30px 32px 28px 32px; margin-bottom: 22px;
            border: 1px solid {BORDER}; border-radius: 20px;
            background: linear-gradient(120deg, {accent}26 0%, {SURFACE} 55%);
        }}
        .hero-kicker {{
            color: {accent}; font-size: 0.72rem; font-weight: 700;
            letter-spacing: 0.18em; text-transform: uppercase; margin-bottom: 10px;
        }}
        .hero-title {{
            color: {TEXT}; font-size: clamp(1.8rem, 3vw, 2.6rem); font-weight: 700;
            letter-spacing: -0.03em; line-height: 1.1; margin: 0 0 10px 0;
        }}
        .hero-sub {{ color: {TEXT_MUTED}; font-size: 1rem; max-width: 860px; line-height: 1.55; }}
        .chips {{ margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }}
        .chip {{
            padding: 5px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 500;
            color: #d8e0e7; background: rgba(255,255,255,0.05); border: 1px solid {BORDER};
        }}
        .section-head {{ margin: 26px 0 12px 0; }}
        .section-title {{ color: {TEXT}; font-size: 1.15rem; font-weight: 650; letter-spacing: -0.01em; }}
        .section-sub {{ color: {TEXT_MUTED}; font-size: 0.9rem; margin-top: 2px; }}
        .card {{
            background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px;
            padding: 18px 20px; height: 100%; min-height: 100%;
        }}
        .card-title {{ color: {TEXT_MUTED}; font-size: 0.75rem; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px; }}
        .card-body {{ color: #d5dee6; font-size: 0.93rem; line-height: 1.55; }}
        .callout {{
            border-left: 3px solid {accent}; background: {SURFACE};
            border-radius: 0 12px 12px 0; padding: 14px 18px; color: #d5dee6;
            font-size: 0.93rem; line-height: 1.55; margin: 8px 0 14px 0;
        }}
        .badge {{
            display: inline-flex; align-items: center; gap: 8px;
            padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: 0.9rem;
            background: rgba(255,255,255,0.04); border: 1px solid {BORDER}; color: {TEXT};
        }}
        .footer {{ color: {TEXT_FAINT}; font-size: 0.8rem; margin-top: 36px; text-align: center; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# COMPONENTS
# --------------------------------------------------

def hero(kicker, title, subtitle, chips=()):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
            <div class="chips">{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, subtitle=""):
    sub = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-head"><div class="section-title">{title}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def card(title, body):
    st.markdown(
        f'<div class="card"><div class="card-title">{title}</div><div class="card-body">{body}</div></div>',
        unsafe_allow_html=True,
    )


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def status_badge(label, level):
    """A status pill: colour + icon + text, never colour alone."""
    color = STATUS[level]
    st.markdown(
        f'<span class="badge"><span style="color:{color}">{STATUS_ICON[level]}</span>{label}</span>',
        unsafe_allow_html=True,
    )


def footer(text):
    st.markdown(f'<div class="footer">{text}</div>', unsafe_allow_html=True)
