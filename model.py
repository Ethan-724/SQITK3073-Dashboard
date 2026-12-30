from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_DB_PATHS = [BASE_DIR / "analytics.db", BASE_DIR / "data" / "analytics.db"]
TABLE_NAME = "state_labour_metrics"
OUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUT_DIR / "charts"

BASE_YEAR = 2015
TRAIN_END_YEAR = 2022
LATEST_YEAR = 2025
FOCUS_STATE = "Johor"


def resolve_db_path() -> Path:
    for path in CANDIDATE_DB_PATHS:
        if path.exists():
            return path
    checked = ", ".join(str(p) for p in CANDIDATE_DB_PATHS)
    raise FileNotFoundError(f"Could not locate analytics.db. Checked: {checked}")


def load_data(db_path: Path) -> pd.DataFrame:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    query = f"""
        SELECT state, year, sector, output_employment,
               wages_median_real, wages_mean_real, prod_to_mean_wage
        FROM {TABLE_NAME}
        ORDER BY state, year
    """
    with sqlite3.connect(uri, uri=True) as conn:
        df = pd.read_sql_query(query, conn)
    if df.empty:
        raise ValueError(f"Table '{TABLE_NAME}' is empty.")
    required = ["output_employment", "wages_mean_real", "wages_median_real"]
    if df[required].isna().any().any():
        raise ValueError("Missing values detected in numeric columns.")
    if (df[required] <= 0).any().any():
        raise ValueError("Non-positive values detected; cannot apply log().")
    if df.duplicated(subset=["state", "year"]).any():
        raise ValueError("Duplicate (state, year) keys detected.")
    return df.sort_values(["state", "year"]).reset_index(drop=True)


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    base = (
        df[df["year"] == BASE_YEAR][["state", "output_employment", "wages_mean_real", "wages_median_real"]]
        .rename(columns={
            "output_employment": "base_prod_2015",
            "wages_mean_real": "base_mean_wage_2015",
            "wages_median_real": "base_median_wage_2015",
        })
    )
    df = df.merge(base, on="state", how="left", validate="many_to_one")
    df["prod_index"] = (df["output_employment"] / df["base_prod_2015"]) * 100.0
    df["mean_wage_index"] = (df["wages_mean_real"] / df["base_mean_wage_2015"]) * 100.0
    df["median_wage_index"] = (df["wages_median_real"] / df["base_median_wage_2015"]) * 100.0
    df["prod_yoy_pct"] = df.groupby("state")["output_employment"].pct_change(fill_method=None) * 100.0
    df["mean_wage_yoy_pct"] = df.groupby("state")["wages_mean_real"].pct_change(fill_method=None) * 100.0
    df["median_wage_yoy_pct"] = df.groupby("state")["wages_median_real"].pct_change(fill_method=None) * 100.0
    df["gap_mean_index"] = df["prod_index"] - df["mean_wage_index"]
    df["gap_median_index"] = df["prod_index"] - df["median_wage_index"]
    df["gap_status"] = np.where(
        df["gap_mean_index"] > 0, "Productivity Outgrew Wages",
        np.where(df["gap_mean_index"] < 0, "Wages Outgrew Productivity", "Parity"),
    )
    df["ln_prod"] = np.log(df["output_employment"])
    df["ln_mean_wage"] = np.log(df["wages_mean_real"])
    df["ln_median_wage"] = np.log(df["wages_median_real"])
    return df


def two_tailed_t_pvalue(t_stat: float, df_deg: int) -> tuple[float, float, str]:
    if scipy_stats is not None:
        return float(2.0 * scipy_stats.t.sf(abs(t_stat), df_deg)), float(scipy_stats.t.ppf(0.975, df_deg)), "exact Student-t"
    return math.erfc(abs(t_stat) / math.sqrt(2.0)), 1.95996, "normal approx"


def f_test_pvalue(f_stat: float, df1: int, df2: int) -> float | None:
    if scipy_stats is not None:
        return float(scipy_stats.f.sf(f_stat, df1, df2))
    return None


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


def fit_oneway_fe(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    data = df[["state", "year", x_col, y_col]].dropna().copy()
    n_obs = len(data)
    n_states = data["state"].nunique()
    k = 1
    x_tilde = data[x_col] - data.groupby("state")[x_col].transform("mean")
    y_tilde = data[y_col] - data.groupby("state")[y_col].transform("mean")
    sxx = float((x_tilde ** 2).sum())
    sxy = float((x_tilde * y_tilde).sum())
    beta = sxy / sxx
    resid = y_tilde - beta * x_tilde
    sse_fe = float((resid ** 2).sum())
    tss_within = float((y_tilde ** 2).sum())
    tss_overall = float(((data[y_col] - data[y_col].mean()) ** 2).sum())

    r2_within = 1.0 - sse_fe / tss_within
    r2_overall = 1.0 - sse_fe / tss_overall
    state_means = data.groupby("state")[[x_col, y_col]].mean()
    alphas = (state_means[y_col] - beta * state_means[x_col]).to_dict()

    df_resid = n_obs - n_states - k
    sigma2 = sse_fe / df_resid
    se_conv = math.sqrt(sigma2 / sxx)
    t_conv = beta / se_conv
    p_conv, t_crit_conv, se_method = two_tailed_t_pvalue(t_conv, df_resid)

    cluster_scores = data.assign(_score=x_tilde * resid).groupby("state")["_score"].sum()
    dof_cr1 = (n_states / (n_states - 1)) * ((n_obs - 1) / df_resid)
    var_cr1 = dof_cr1 * float((cluster_scores ** 2).sum()) / (sxx ** 2)
    se_cluster = math.sqrt(var_cr1)
    t_cluster = beta / se_cluster
    df_cluster = n_states - 1
    p_cluster, t_crit_cluster, _ = two_tailed_t_pvalue(t_cluster, df_cluster)

    x_p = data[x_col] - data[x_col].mean()
    y_p = data[y_col] - data[y_col].mean()
    beta_pool = float((x_p * y_p).sum() / (x_p ** 2).sum())
    alpha_pool = float(data[y_col].mean() - beta_pool * data[x_col].mean())
    resid_pool = data[y_col] - (alpha_pool + beta_pool * data[x_col])
    sse_pool = float((resid_pool ** 2).sum())
    r2_pool = 1.0 - sse_pool / tss_overall
    df1 = n_states - 1
    f_stat = ((sse_pool - sse_fe) / df1) / (sse_fe / df_resid)
    f_pval = f_test_pvalue(f_stat, df1, df_resid)

    return {
        "n_obs": int(n_obs), "n_states": int(n_states), "beta": float(beta),
        "se_conv": float(se_conv), "t_conv": float(t_conv), "p_conv": float(p_conv),
        "ci95_conv": [float(beta - t_crit_conv * se_conv), float(beta + t_crit_conv * se_conv)],
        "se_cluster": float(se_cluster), "t_cluster": float(t_cluster), "p_cluster": float(p_cluster),
        "df_cluster": int(df_cluster),
        "ci95_cluster": [float(beta - t_crit_cluster * se_cluster), float(beta + t_crit_cluster * se_cluster)],
        "r2_within": float(r2_within), "r2_overall": float(r2_overall),
        "rmse_log_in_sample": float(math.sqrt(sse_fe / n_obs)),
        "alphas": {k_st: float(v) for k_st, v in alphas.items()},
        "pooled_beta": float(beta_pool), "pooled_alpha": float(alpha_pool), "pooled_r2": float(r2_pool),
        "f_test_fe": float(f_stat), "f_test_df": [int(df1), int(df_resid)], "f_test_pvalue": f_pval,
        "inference_method": se_method,
    }


def fit_twoway_fe(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    data = df[["state", "year", x_col, y_col]].dropna().copy()
    state_dummies = pd.get_dummies(data["state"], drop_first=False, dtype=float)
    year_dummies = pd.get_dummies(data["year"], drop_first=True, dtype=float)
    X = pd.concat([data[[x_col]].astype(float), state_dummies, year_dummies], axis=1).to_numpy()
    y = data[y_col].astype(float).to_numpy()
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sse = float((resid ** 2).sum())
    y_tilde = data[y_col] - data.groupby("state")[y_col].transform("mean")
    r2_within = 1.0 - sse / float((y_tilde ** 2).sum())
    df_resid = len(data) - X.shape[1]
    s2 = sse / df_resid
    se_conv = float(np.sqrt((s2 * np.linalg.pinv(X.T @ X))[0, 0]))
    t_conv = float(coef[0] / se_conv)
    p_conv, _, _ = two_tailed_t_pvalue(t_conv, df_resid)
    return {
        "beta": float(coef[0]), "se_conv": se_conv, "t_conv": t_conv,
        "p_conv": p_conv, "r2_within_vs_state_mean": float(r2_within),
        "df_resid": int(df_resid),
    }


def evaluate_holdout(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    train = df[df["year"] <= TRAIN_END_YEAR].copy()
    test = df[df["year"] > TRAIN_END_YEAR].copy()
    train_fe = fit_oneway_fe(train, "ln_prod", "ln_mean_wage")

    test["pred_ln_mean_wage"] = test["state"].map(train_fe["alphas"]) + train_fe["beta"] * test["ln_prod"]
    test["pred_mean_wage_rm"] = np.exp(test["pred_ln_mean_wage"])
    test["error_rm"] = test["wages_mean_real"] - test["pred_mean_wage_rm"]

    naive_map = train[train["year"] == TRAIN_END_YEAR].set_index("state")["wages_mean_real"].to_dict()
    test["naive_pred_rm"] = test["state"].map(naive_map)
    naive_err = test["wages_mean_real"] - test["naive_pred_rm"]

    err_rm = test["error_rm"]
    err_log = test["ln_mean_wage"] - test["pred_ln_mean_wage"]
    mae_rm = float(err_rm.abs().mean())
    mse_rm = float((err_rm ** 2).mean())
    rmse_rm = float(math.sqrt(mse_rm))
    mape_pct = float((err_rm.abs() / test["wages_mean_real"]).mean() * 100.0)
    mfe_rm = float(err_rm.mean())
    oos_r2_log = 1.0 - float((err_log ** 2).sum()) / float(((test["ln_mean_wage"] - test["ln_mean_wage"].mean()) ** 2).sum())

    naive_mae = float(naive_err.abs().mean())
    naive_rmse = float(math.sqrt((naive_err ** 2).mean()))
    naive_mape = float((naive_err.abs() / test["wages_mean_real"]).mean() * 100.0)
    naive_mfe = float(naive_err.mean())

    metrics = {
        "train_years": f"{BASE_YEAR}-{TRAIN_END_YEAR}",
        "test_years": f"{TRAIN_END_YEAR + 1}-{LATEST_YEAR}",
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_beta": float(train_fe["beta"]), "train_r2_within": float(train_fe["r2_within"]),
        "mae_rm": mae_rm, "mse_rm": mse_rm, "rmse_rm": rmse_rm,
        "mape_pct": mape_pct, "mfe_bias_rm": mfe_rm, "oos_r2_log": float(oos_r2_log),
        "naive_mae_rm": naive_mae, "naive_rmse_rm": naive_rmse,
        "naive_mape_pct": naive_mape, "naive_mfe_bias_rm": naive_mfe,
        "beats_naive_rmse": bool(rmse_rm < naive_rmse),
    }
    cols = ["state", "year", "output_employment", "wages_mean_real", "pred_mean_wage_rm", "error_rm", "naive_pred_rm"]
    return metrics, test[cols].copy()


def build_charts(df: pd.DataFrame, latest: pd.DataFrame, holdout_df: pd.DataFrame, holdout_metrics: dict, chart_dir: Path) -> None:
    chart_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    johor = df[df["state"] == FOCUS_STATE].sort_values("year")
    avg16 = df.groupby("year")[["prod_index", "mean_wage_index"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.plot(johor["year"], johor["prod_index"], marker="o", linewidth=2.3, color="#1f4e79", label="Johor Productivity Index")
    ax.plot(johor["year"], johor["mean_wage_index"], marker="s", linewidth=2.3, color="#c0504d", label="Johor Real Mean Wage Index")
    ax.plot(johor["year"], johor["median_wage_index"], marker="^", linewidth=1.6, linestyle="--", color="#e07b39", label="Johor Real Median Wage Index")
    ax.plot(avg16["year"], avg16["prod_index"], linestyle=":", linewidth=1.8, color="#4f81bd", label="16-State Mean Productivity")
    ax.plot(avg16["year"], avg16["mean_wage_index"], linestyle=":", linewidth=1.8, color="#6aa84f", label="16-State Mean Real Wage")
    ax.axhline(100, color="gray", linewidth=0.8)
    ax.set_title(f"{FOCUS_STATE}: Productivity vs Real Wages (Index, {BASE_YEAR} = 100)", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Index (2015 = 100)")
    ax.set_xticks(sorted(df["year"].unique()))
    ax.legend(fontsize=8.5, frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.01, 0.01, "Source: DOSM OpenDOSM via analytics.db (16 states & federal territories).", fontsize=7.5, color="gray")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(chart_dir / "fig1_johor_indexed_trends.png", dpi=200)
    plt.close(fig)

    g_df = latest.sort_values("gap_mean_index", ascending=True)
    colors = ["#c0504d" if v > 0 else "#2f75b5" for v in g_df["gap_mean_index"]]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    bars = ax.barh(g_df["state"], g_df["gap_mean_index"], color=colors)
    for bar, st, val in zip(bars, g_df["state"], g_df["gap_mean_index"]):
        if st == FOCUS_STATE:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.6)
        offset = 0.8 if val >= 0 else -0.8
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlim(g_df["gap_mean_index"].min() - 8, g_df["gap_mean_index"].max() + 8)
    ax.set_title(f"Wage-Productivity Gap by State ({LATEST_YEAR})\nPositive = Productivity Outgrew Wages (2015 = 100)", fontweight="bold")
    ax.set_xlabel("Gap (Productivity Index − Real Mean Wage Index, index pts)")
    ax.grid(axis="x", alpha=0.25)
    n_pos = int((g_df["gap_mean_index"] > 0).sum())
    n_neg = int((g_df["gap_mean_index"] < 0).sum())
    fig.text(0.01, 0.01, f"Red = productivity outgrew wages ({n_pos} states); Blue = wages outgrew productivity ({n_neg} states). Black outline = {FOCUS_STATE}.", fontsize=7.5, color="gray")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(chart_dir / "fig2_2025_wage_productivity_gap.png", dpi=200)
    plt.close(fig)

    a_df = latest.sort_values("alignment_score_pct", ascending=True)
    colors = ["#c0504d" if v < 0 else "#2e8b57" for v in a_df["alignment_score_pct"]]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    bars = ax.barh(a_df["state"], a_df["alignment_score_pct"], color=colors)
    for bar, st, val in zip(bars, a_df["state"], a_df["alignment_score_pct"]):
        if st == FOCUS_STATE:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.6)
        offset = 0.4 if val >= 0 else -0.4
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}%", va="center", ha=ha, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlim(a_df["alignment_score_pct"].min() - 3.5, a_df["alignment_score_pct"].max() + 3.5)
    ax.set_title(f"Fixed-Effects Pay Alignment Score by State ({LATEST_YEAR})\nNegative = Actual Wage Below Productivity-Implied Level", fontweight="bold")
    ax.set_xlabel("Alignment Score (% deviation from FE-implied real mean wage)")
    ax.grid(axis="x", alpha=0.25)
    fig.text(0.01, 0.01, "Within-state FE benchmark relative to each state's 2015-2025 trajectory. Black outline = Johor.", fontsize=7.5, color="gray")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(chart_dir / "fig3_2025_alignment_scores.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    min_v = float(min(holdout_df["wages_mean_real"].min(), holdout_df["pred_mean_wage_rm"].min())) * 0.94
    max_v = float(max(holdout_df["wages_mean_real"].max(), holdout_df["pred_mean_wage_rm"].max())) * 1.06
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="gray", linewidth=1.2, label="Perfect Prediction (45°)")
    for yr, color in [(2023, "#4f81bd"), (2024, "#e07b39"), (2025, "#c0504d")]:
        sub = holdout_df[holdout_df["year"] == yr]
        ax.scatter(sub["wages_mean_real"], sub["pred_mean_wage_rm"], s=48, alpha=0.88, color=color, label=str(yr))
    johor_ho = holdout_df[holdout_df["state"] == FOCUS_STATE]
    ax.scatter(johor_ho["wages_mean_real"], johor_ho["pred_mean_wage_rm"], s=85, facecolors="none", edgecolors="black", linewidths=1.4, label="Johor (2023-2025)")
    ax.set_xlim(min_v, max_v)
    ax.set_ylim(min_v, max_v)
    ax.set_xlabel("Actual Real Mean Wage (RM, 2010 prices)")
    ax.set_ylabel("FE Predicted Real Mean Wage (RM, 2010 prices)")
    ax.set_title(
        f"Hold-Out Test ({TRAIN_END_YEAR + 1}-{LATEST_YEAR}, n = {holdout_metrics['n_test']})\n"
        f"RMSE = RM {holdout_metrics['rmse_rm']:.1f} | MAPE = {holdout_metrics['mape_pct']:.2f}% | Bias = RM {holdout_metrics['mfe_bias_rm']:+.1f}",
        fontweight="bold",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "fig4_holdout_actual_vs_predicted.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = resolve_db_path()
    df = compute_metrics(load_data(db_path))

    fe_mean = fit_oneway_fe(df, "ln_prod", "ln_mean_wage")
    df["fe_alpha"] = df["state"].map(fe_mean["alphas"])
    df["pred_ln_mean_wage"] = df["fe_alpha"] + fe_mean["beta"] * df["ln_prod"]
    df["pred_mean_wage_rm"] = np.exp(df["pred_ln_mean_wage"])
    df["fe_residual_log"] = df["ln_mean_wage"] - df["pred_ln_mean_wage"]
    df["alignment_score_pct"] = (np.exp(df["fe_residual_log"]) - 1.0) * 100.0
    df["hr_risk_tier"] = df["alignment_score_pct"].apply(classify_alignment)

    fe_median = fit_oneway_fe(df, "ln_prod", "ln_median_wage")
    twoway_mean = fit_twoway_fe(df, "ln_prod", "ln_mean_wage")
    twoway_median = fit_twoway_fe(df, "ln_prod", "ln_median_wage")
    holdout_metrics, holdout_df = evaluate_holdout(df)

    years_span = LATEST_YEAR - BASE_YEAR
    base_lookup = df[df["year"] == BASE_YEAR].set_index("state")
    latest = df[df["year"] == LATEST_YEAR].copy()
    latest["prod_cagr_pct"] = ((latest["output_employment"] / latest["state"].map(base_lookup["output_employment"])) ** (1.0 / years_span) - 1.0) * 100.0
    latest["mean_wage_cagr_pct"] = ((latest["wages_mean_real"] / latest["state"].map(base_lookup["wages_mean_real"])) ** (1.0 / years_span) - 1.0) * 100.0
    latest["median_wage_cagr_pct"] = ((latest["wages_median_real"] / latest["state"].map(base_lookup["wages_median_real"])) ** (1.0 / years_span) - 1.0) * 100.0
    latest = latest.sort_values("alignment_score_pct").reset_index(drop=True)

    df.to_csv(OUT_DIR / "model_panel_results.csv", index=False)
    latest.to_csv(OUT_DIR / "model_latest_year_ranking.csv", index=False)
    holdout_df.to_csv(OUT_DIR / "holdout_predictions_2023_2025.csv", index=False)
    summary = {
        "database": db_path.name,
        "table": TABLE_NAME,
        "primary_fe_mean_wage": fe_mean,
        "robustness_fe_median_wage": fe_median,
        "sensitivity_twoway_mean": twoway_mean,
        "sensitivity_twoway_median": twoway_median,
        "holdout_validation": holdout_metrics,
    }
    (OUT_DIR / "model_metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    build_charts(df, latest, holdout_df, holdout_metrics, CHART_DIR)
    print(f"Done! Beta = {fe_mean['beta']:.4f}, Within R2 = {fe_mean['r2_within']:.4f}, Holdout RMSE = RM {holdout_metrics['rmse_rm']:.2f}")


if __name__ == "__main__":
    main()