from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_DB_PATHS = [BASE_DIR / "analytics.db", BASE_DIR / "data" / "analytics.db"]
OUT_DIR = BASE_DIR / "outputs"
TABLE_NAME = "state_labour_metrics"

BASE_YEAR = 2015
DEFAULT_FOCUS_STATE = "Johor"

THEME_PRESETS = {
    "Blue": {
        "bg": "#F0F6FC",
        "sidebar": "#DCEAF7",
        "card_bg": "#FFFFFF",
        "plot_bg": "#F8FBFF",
        "text": "#102A43",
        "heading": "#0F4C81",
        "accent": "#1D70B8",
        "secondary": "#7FB3D5",
    },
    "Pink": {
        "bg": "#FFF0F5",
        "sidebar": "#FCE4EC",
        "card_bg": "#FFFFFF",
        "plot_bg": "#FFF8FA",
        "text": "#4A153B",
        "heading": "#AD1457",
        "accent": "#E91E63",
        "secondary": "#F48FB1",
    },
    "Mint": {
        "bg": "#EEFBF6",
        "sidebar": "#D5F3E8",
        "card_bg": "#FFFFFF",
        "plot_bg": "#F6FDFA",
        "text": "#0F3D2E",
        "heading": "#0E7456",
        "accent": "#16A085",
        "secondary": "#76D7C4",
    },
    "Lavender": {
        "bg": "#F5F2FC",
        "sidebar": "#E6DDF8",
        "card_bg": "#FFFFFF",
        "plot_bg": "#FAF8FE",
        "text": "#2B1E4A",
        "heading": "#5E35B1",
        "accent": "#7E57C2",
        "secondary": "#B39DDB",
    },
    "Slate": {
        "bg": "#F4F6F8",
        "sidebar": "#E2E8F0",
        "card_bg": "#FFFFFF",
        "plot_bg": "#F9FAFB",
        "text": "#1E293B",
        "heading": "#0F172A",
        "accent": "#475569",
        "secondary": "#94A3B8",
    },
}

st.set_page_config(
    page_title="SQITK 3073 — Wage & Productivity Dashboard",
    layout="wide",
)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{max(0, min(255, int(v))):02X}" for v in rgb)


def blend_hex(hex_a: str, hex_b: str, ratio: float) -> str:
    r1, g1, b1 = hex_to_rgb(hex_a)
    r2, g2, b2 = hex_to_rgb(hex_b)
    return rgb_to_hex((
        r1 + (r2 - r1) * ratio,
        g1 + (g2 - g1) * ratio,
        b1 + (b2 - b1) * ratio,
    ))


def darken_hex(hex_color: str, factor: float = 0.75) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return rgb_to_hex((r * factor, g * factor, b * factor))


def apply_custom_theme(bg: str, sidebar: str, accent: str, text: str) -> dict[str, str]:
    heading = darken_hex(accent, 0.72)
    accent_hover = darken_hex(accent, 0.85)
    border = blend_hex(accent, "#FFFFFF", 0.72)
    plot_bg = blend_hex(bg, "#FFFFFF", 0.55)
    secondary = blend_hex(accent, "#FFFFFF", 0.55)
    shadow_rgb = hex_to_rgb(heading)

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar};
        }}
        h1, h2, h3, [data-testid="stMetricValue"] {{
            color: {heading};
        }}
        [data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid {border};
            border-radius: 12px;
            padding: 12px 16px;
            box-shadow: 0 2px 6px rgba({shadow_rgb[0]}, {shadow_rgb[1]}, {shadow_rgb[2]}, 0.08);
        }}
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            color: {heading};
            border-bottom-color: {accent};
        }}
        .stDownloadButton > button, .stButton > button {{
            background-color: {accent};
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
        }}
        .stDownloadButton > button:hover, .stButton > button:hover {{
            background-color: {accent_hover};
            color: #FFFFFF;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return {
        "bg": bg,
        "plot_bg": plot_bg,
        "text": text,
        "heading": heading,
        "accent": accent,
        "secondary": secondary,
    }


def resolve_db_path() -> Path | None:
    for p in CANDIDATE_DB_PATHS:
        if p.exists():
            return p
    return None


@st.cache_data
def load_sqlite_metrics(db_path_str: str) -> pd.DataFrame:
    uri = f"{Path(db_path_str).resolve().as_uri()}?mode=ro"
    query = f"""
        SELECT state, year, sector, output_employment,
               wages_median_real, wages_mean_real, prod_to_mean_wage
        FROM {TABLE_NAME}
        ORDER BY state, year
    """
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(query, conn)


@st.cache_data
def load_optional_outputs(out_dir_str: str) -> dict:
    out_dir = Path(out_dir_str)
    data: dict = {}
    panel_csv = out_dir / "model_panel_results.csv"
    ranking_csv = out_dir / "model_latest_year_ranking.csv"
    holdout_csv = out_dir / "holdout_predictions_2023_2025.csv"
    metrics_json = out_dir / "model_metrics.json"

    if panel_csv.exists():
        data["panel"] = pd.read_csv(panel_csv)
    if ranking_csv.exists():
        data["ranking"] = pd.read_csv(ranking_csv)
    if holdout_csv.exists():
        data["holdout"] = pd.read_csv(holdout_csv)
    if metrics_json.exists():
        data["metrics"] = json.loads(metrics_json.read_text(encoding="utf-8"))
    return data


def compute_fallback_panel(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    base = (
        df[df["year"] == BASE_YEAR][
            ["state", "output_employment", "wages_mean_real", "wages_median_real"]
        ]
        .rename(
            columns={
                "output_employment": "base_prod_2015",
                "wages_mean_real": "base_mean_wage_2015",
                "wages_median_real": "base_median_wage_2015",
            }
        )
    )
    df = df.merge(base, on="state", how="left")
    df["prod_index"] = (df["output_employment"] / df["base_prod_2015"]) * 100.0
    df["mean_wage_index"] = (df["wages_mean_real"] / df["base_mean_wage_2015"]) * 100.0
    df["median_wage_index"] = (df["wages_median_real"] / df["base_median_wage_2015"]) * 100.0
    df["gap_mean_index"] = df["prod_index"] - df["mean_wage_index"]
    return df


def classify_alignment(score_pct: float) -> str:
    if score_pct <= -3.0:
        return "High Retention Risk"
    if score_pct < -1.0:
        return "Moderate Retention Risk"
    if score_pct <= 1.0:
        return "Aligned"
    if score_pct < 3.0:
        return "Moderate Cost Pressure"
    return "High Cost Pressure"


# Sidebar appearance controls (initialized before applying CSS)
st.sidebar.header("Appearance")
preset_name = st.sidebar.selectbox("Color Preset", list(THEME_PRESETS.keys()), index=0)
preset = THEME_PRESETS[preset_name]

if st.session_state.get("_last_preset") != preset_name:
    st.session_state["_last_preset"] = preset_name
    st.session_state["theme_accent"] = preset["accent"]
    st.session_state["theme_bg"] = preset["bg"]
    st.session_state["theme_sidebar"] = preset["sidebar"]
    st.session_state["theme_text"] = preset["text"]

accent_color = st.sidebar.color_picker("Accent Color", key="theme_accent")
bg_color = st.sidebar.color_picker("Background Color", key="theme_bg")
sidebar_color = st.sidebar.color_picker("Sidebar Color", key="theme_sidebar")
text_color = st.sidebar.color_picker("Text Color", key="theme_text")

palette = apply_custom_theme(bg_color, sidebar_color, accent_color, text_color)

db_path = resolve_db_path()
if db_path is None:
    st.error("Could not find `analytics.db`. Run `build_db.py` first.")
    st.stop()

raw_df = load_sqlite_metrics(str(db_path))
if raw_df.empty:
    st.warning(f"Table `{TABLE_NAME}` is empty.")
    st.stop()

outputs = load_optional_outputs(str(OUT_DIR))
panel_df = outputs.get("panel", compute_fallback_panel(raw_df))
holdout_df = outputs.get("holdout")
metrics_json = outputs.get("metrics", {})

st.title("State Labour Productivity & Real Wage Decision Support")
st.caption(f"Source DB: `{db_path.name}` · Table: `{TABLE_NAME}` · Base Year: {BASE_YEAR} = 100")

states = sorted(panel_df["state"].unique().tolist())
years = sorted(panel_df["year"].unique().tolist())
default_focus_idx = states.index(DEFAULT_FOCUS_STATE) if DEFAULT_FOCUS_STATE in states else 0

st.sidebar.header("Filters")
focus_state = st.sidebar.selectbox("Focus State", states, index=default_focus_idx)
selected_states = st.sidebar.multiselect("Compare States", states, default=states)
year_range = st.sidebar.slider(
    "Year Range",
    min_value=int(min(years)),
    max_value=int(max(years)),
    value=(int(min(years)), int(max(years))),
)

filtered = panel_df[
    (panel_df["state"].isin(selected_states if selected_states else states))
    & (panel_df["year"] >= year_range[0])
    & (panel_df["year"] <= year_range[1])
].copy()

if filtered.empty:
    st.warning("No rows match the selected filters.")
    st.stop()

focus_sub = filtered[filtered["state"] == focus_state].sort_values("year")
latest_row = focus_sub.iloc[-1] if not focus_sub.empty else filtered.sort_values("year").iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{focus_state} Productivity Index", f"{latest_row['prod_index']:.1f}")
c2.metric(f"{focus_state} Real Mean Wage (RM)", f"{latest_row['wages_mean_real']:.1f}")
c3.metric("Wage–Productivity Gap (pts)", f"{latest_row['gap_mean_index']:+.1f}")
if "alignment_score_pct" in latest_row and pd.notna(latest_row["alignment_score_pct"]):
    score = float(latest_row["alignment_score_pct"])
    c4.metric("FE Alignment Score", f"{score:+.1f}%", classify_alignment(score))
else:
    c4.metric("Prod / Mean Wage Ratio", f"{latest_row['prod_to_mean_wage']:.2f}")

tab_overview, tab_model, tab_support = st.tabs(
    ["Overview & Indexed Trends", "Model Validation & Rankings", "Departmental Decision Support"]
)

with tab_overview:
    st.subheader(f"{focus_state}: Indexed Productivity vs. Real Wages")
    if not focus_sub.empty:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        fig.patch.set_facecolor(palette["bg"])
        ax.set_facecolor(palette["plot_bg"])
        ax.plot(focus_sub["year"], focus_sub["prod_index"], marker="o", color=palette["heading"], linewidth=2.2, label="Productivity Index")
        ax.plot(focus_sub["year"], focus_sub["mean_wage_index"], marker="s", color=palette["accent"], linewidth=2.2, label="Real Mean Wage Index")
        ax.plot(focus_sub["year"], focus_sub["median_wage_index"], marker="^", linestyle="--", color=palette["secondary"], linewidth=1.8, label="Real Median Wage Index")
        ax.axhline(100, color=palette["text"], linewidth=0.8, alpha=0.5)
        ax.set_ylabel(f"Index ({BASE_YEAR} = 100)")
        ax.tick_params(colors=palette["text"])
        ax.yaxis.label.set_color(palette["text"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25, color=palette["secondary"])
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    latest_yr_df = filtered[filtered["year"] == filtered["year"].max()].sort_values("gap_mean_index")
    st.subheader(f"Wage–Productivity Gap ({int(filtered['year'].max())})")
    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    fig2.patch.set_facecolor(palette["bg"])
    ax2.set_facecolor(palette["plot_bg"])
    colors = [palette["heading"] if v > 0 else palette["secondary"] for v in latest_yr_df["gap_mean_index"]]
    ax2.barh(latest_yr_df["state"], latest_yr_df["gap_mean_index"], color=colors)
    ax2.axvline(0, color=palette["text"], linewidth=0.9)
    ax2.set_xlabel("Productivity Index − Real Mean Wage Index (pts)")
    ax2.tick_params(colors=palette["text"])
    ax2.xaxis.label.set_color(palette["text"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", alpha=0.25, color=palette["secondary"])
    st.pyplot(fig2, width="stretch")
    plt.close(fig2)

with tab_model:
    fe_mean = metrics_json.get("primary_fe_mean_wage", {})
    ho = metrics_json.get("holdout_validation", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("FE Beta (ln wage ~ ln prod)", f"{fe_mean.get('beta', float('nan')):.4f}")
    m2.metric("Within R²", f"{fe_mean.get('r2_within', float('nan')):.4f}")
    m3.metric("Holdout RMSE (RM)", f"{ho.get('rmse_rm', float('nan')):.1f}")
    m4.metric("Holdout MAPE (%)", f"{ho.get('mape_pct', float('nan')):.2f}%")

    if "alignment_score_pct" in filtered.columns:
        rank_yr = filtered[filtered["year"] == filtered["year"].max()][
            [
                "state",
                "year",
                "output_employment",
                "wages_mean_real",
                "pred_mean_wage_rm",
                "alignment_score_pct",
                "hr_risk_tier",
            ]
        ].sort_values("alignment_score_pct")
        st.dataframe(rank_yr, width="stretch", hide_index=True)

    if holdout_df is not None and not holdout_df.empty:
        st.subheader("Hold-Out Actual vs. Predicted (2023–2025)")
        fig3, ax3 = plt.subplots(figsize=(6.5, 4.8))
        fig3.patch.set_facecolor(palette["bg"])
        ax3.set_facecolor(palette["plot_bg"])
        min_v = float(min(holdout_df["wages_mean_real"].min(), holdout_df["pred_mean_wage_rm"].min())) * 0.95
        max_v = float(max(holdout_df["wages_mean_real"].max(), holdout_df["pred_mean_wage_rm"].max())) * 1.05
        ax3.plot([min_v, max_v], [min_v, max_v], linestyle="--", color=palette["heading"], label="45° Parity")
        ax3.scatter(holdout_df["wages_mean_real"], holdout_df["pred_mean_wage_rm"], color=palette["accent"], alpha=0.85, label="All States")
        ho_focus = holdout_df[holdout_df["state"] == focus_state]
        if not ho_focus.empty:
            ax3.scatter(
                ho_focus["wages_mean_real"],
                ho_focus["pred_mean_wage_rm"],
                s=90,
                facecolors="none",
                edgecolors=palette["text"],
                linewidths=1.8,
                label=focus_state,
            )
        ax3.set_xlabel("Actual Real Mean Wage (RM)")
        ax3.set_ylabel("Predicted Real Mean Wage (RM)")
        ax3.tick_params(colors=palette["text"])
        ax3.xaxis.label.set_color(palette["text"])
        ax3.yaxis.label.set_color(palette["text"])
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.legend(frameon=False)
        ax3.grid(alpha=0.25, color=palette["secondary"])
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)

with tab_support:
    st.subheader("Risk Tier Filtering & Export")
    if "alignment_score_pct" in filtered.columns:
        threshold = st.slider("Retention Risk Cutoff (%)", min_value=-10.0, max_value=0.0, value=-3.0, step=0.5)
        latest_all = filtered[filtered["year"] == filtered["year"].max()].copy()
        flagged = latest_all[latest_all["alignment_score_pct"] <= threshold].sort_values("alignment_score_pct")
        st.write(f"States at or below **{threshold:.1f}%** alignment score: **{len(flagged)}**")
        st.dataframe(
            flagged[["state", "alignment_score_pct", "gap_mean_index", "wages_mean_real", "pred_mean_wage_rm"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Run `model.py` to generate `outputs/model_panel_results.csv` for FE alignment scores and risk tiers.")

    st.download_button(
        label="Download Filtered Data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_labour_metrics.csv",
        mime="text/csv",
    )
