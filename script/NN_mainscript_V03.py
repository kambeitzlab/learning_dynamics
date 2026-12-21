#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NormTrain: latent learning-trajectory model of cognitive training (PPCA) and
prediction of transfer outcomes (subjective CFQ, objective Raven's matrices).

Pipeline
--------
 1. Load data, restrict to adults
 2. Descriptives (age, missingness, training engagement)
 3. Normalise task scores by the SD of each task's first session
 4. Training-trajectory figures
 5. Train/test split and PPCA model selection (R2 vs. number of components)
 6. Hold-out prediction of task trajectories (observed vs. withheld)
 7. Factor loadings: heatmaps, task clustering, loading trajectories
 8. Loadings vs. manually coded task features (process features)
 9. Transfer outcome 1: CFQ (pre/post, stepwise regression)
10. Transfer outcome 2: Raven's matrices (RPM) and other assessments
11. Combined pre/post figure
12. Selection analysis (included vs. excluded users)

Required input files (in BASE_DIR)
----------------------------------
 subject_task_difficulty_first12sess_v3.csv, yob_info.csv,
 taskfeatures_neuronation_20251218.csv, selected_windows_v3.csv,
 cfq_df_v3.parquet, assessment_df_v3.parquet

Outputs: figures/ (png), output/ (csv, docx)

Requirements: numpy, pandas, polars, scipy, statsmodels, seaborn,
matplotlib, python-docx, ppca_lab
"""

# =============================================================================
# 0. CONFIGURATION AND IMPORTS
# =============================================================================
import os
import re
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list

from ppca_lab import PPCA

# Directory holding the input files; set NORMTRAIN_DIR or run from that folder
BASE_DIR = Path(os.environ.get("NORMTRAIN_DIR", ".")).resolve()
os.chdir(BASE_DIR)
FIG_DIR = Path("figures")
OUT_DIR = Path("output")
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
N_FACTORS = 7                       # latent factors analysed downstream
N_SESSIONS = 12                     # sessions per task
N_COMPONENTS_RANGE = range(2, 13)   # PPCA model selection range
K_HOLDOUTS = 10                     # random hold-out sets per task
HOLDOUT_SIZE = 100                  # subjects per hold-out set
PPCA_MAX_ITER_HOLDOUT = 30
LOADING_THRESHOLD = 0.1             # Comrey & Lee (1992): salient loading
CORR_THRESHOLD = 0.25               # Cohen (1988): small effect
N_PROCESS_FEATURES = 17             # first 17 coded features = process features
MAX_GAP_DAYS = 30                   # max distance of pre/post measure from window
EXCLUDE_TASKS = ["IQube"]           # excluded from all PPCA analyses
RECOMPUTE_HOLDOUT = False           # True = rerun the (slow) hold-out loop
SHOW_FIGURES = False                # True = also display figures interactively

np.random.seed(SEED)
random.seed(SEED)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def save_fig(fig, name, dpi=300):
    """Save a figure to FIG_DIR, optionally show it, then close it."""
    fig.savefig(FIG_DIR / name, dpi=dpi, bbox_inches="tight", facecolor="white")
    if SHOW_FIGURES:
        plt.show()
    plt.close(fig)


def clean_spines(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def describe_series(s, label):
    print(f"\n{label}")
    print(s.describe())
    print(f"M = {s.mean():.2f}, Mdn = {s.median():.2f}, SD = {s.std():.2f}")


# ---- heatmaps with one block of N_SESSIONS columns per factor ---------------
def add_asterisks(ax, mat, threshold):
    with np.errstate(invalid="ignore"):
        rows, cols = np.where(np.abs(mat) >= threshold)   # NaN never salient
    for r, c in zip(rows, cols):
        ax.text(c, r, "*", ha="center", va="center", fontsize=9,
                fontweight="bold", color="black", zorder=60)


def add_block_grid(ax, n_rows, n_cols, heavy_lw=2.0):
    ns = N_SESSIONS
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="black", linestyle="-", linewidth=0.3, zorder=40)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)
    for k in range(1, n_cols // ns):                    # between factors
        ax.axvline(k * ns - 0.5, color="black", linewidth=heavy_lw, zorder=50)
    for k in range(n_cols // ns):                       # between session 6 and 7
        ax.axvline(k * ns + 5.5, color="black", linewidth=0.4, zorder=50)


def plot_block_heatmap(mat, row_labels, fname, title, cbar_label, vmax,
                       threshold, legend_text, fig_width=12, title_size=14,
                       heavy_lw=2.0):
    n_rows, n_cols = mat.shape
    n_blocks = n_cols // N_SESSIONS
    fig, ax = plt.subplots(figsize=(fig_width, max(8, 0.3 * n_rows + 2)))
    cmap = plt.cm.coolwarm.copy()
    cmap.set_bad("white")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                   interpolation="none")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=12)
    ax.set_xticks([N_SESSIONS / 2 - 0.5 + k * N_SESSIONS for k in range(n_blocks)])
    ax.set_xticklabels([str(k + 1) for k in range(n_blocks)], fontsize=12,
                       fontweight="bold")
    ax.xaxis.tick_top()
    add_asterisks(ax, mat, threshold)
    add_block_grid(ax, n_rows, n_cols, heavy_lw)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.8)
    cbar.set_label(cbar_label, fontsize=12)
    ax.set_title(title, pad=45, fontsize=title_size, fontweight="bold")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.text(0.98, 0.012, legend_text, fontsize=10, ha="right", va="bottom")
    save_fig(fig, fname)


def build_loading_matrix(S, columns, n_comp):
    """Rearrange loadings (components x features) into tasks x (components*sessions)."""
    pattern = re.compile(r"^(.+)_session_?(\d+)$")
    parsed_cols = [pattern.match(c).groups() for c in columns]
    task_list = sorted({t for t, _ in parsed_cols})
    t_idx = {t: i for i, t in enumerate(task_list)}
    M = np.full((len(task_list), n_comp * N_SESSIONS), np.nan)
    for j, (t, s) in enumerate(parsed_cols):
        for comp in range(n_comp):
            M[t_idx[t], comp * N_SESSIONS + int(s) - 1] = S[comp, j]
    return M, task_list


def clean_label(s):
    return (s.replace("_", " ")
             .replace("Numeric Spatial Sequences", "Numeric & Spatial Sequences")
             .title())


# ---- oblique rotation of the loadings (promax = varimax + power target) -------
def varimax(L, max_iter=500, tol=1e-8):
    """Orthogonal varimax rotation matrix R for loadings L (features x factors)."""
    p, k = L.shape
    R, crit = np.eye(k), 0
    for _ in range(max_iter):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr * (Lr ** 2).sum(axis=0) / p))
        R = u @ vt
        if s.sum() < crit * (1 + tol):
            break
        crit = s.sum()
    return R


def promax(L, power=4):
    """Oblique promax rotation matrix for loadings L (features x factors)."""
    R = varimax(L)
    Lv = L @ R
    target = Lv * np.abs(Lv) ** (power - 1)
    U = np.linalg.lstsq(Lv, target, rcond=None)[0]
    U = U * np.sqrt(np.diag(np.linalg.inv(U.T @ U)))
    return R @ U


def to_wide(df, value_col):
    d = df.assign(task_session=df["task"] + "_session" + df["session"].astype(str))
    return d.pivot(index="uid", columns="task_session", values=value_col).reset_index()


# ---- pre/post outcome windows -------------------------------------------------
def pair_pre_post(windows, records, extra_keys=(), max_gap_days=MAX_GAP_DAYS):
    """
    For every window, take the most recent record up to max_gap_days BEFORE
    window_start (pre) and the earliest record up to max_gap_days AFTER
    window_end (post). `records` needs columns uid, date, score (+ extra_keys).
    Only windows with both pre and post are returned.
    """
    keys = ["uid", "window_start", "window_end", *extra_keys]
    gap = pl.duration(days=max_gap_days)
    joined = windows.join(records, on="uid", how="inner")

    pre = (
        joined
        .filter((pl.col("date") <= pl.col("window_start")) &
                (pl.col("date") >= pl.col("window_start") - gap))
        .sort(keys + ["date"], descending=[False] * len(keys) + [True])
        .group_by(keys).first()
        .select(keys + [pl.col("score").alias("pre_score"),
                        pl.col("date").alias("pre_date")])
    )
    post = (
        joined
        .filter((pl.col("date") >= pl.col("window_end")) &
                (pl.col("date") <= pl.col("window_end") + gap))
        .sort(keys + ["date"])
        .group_by(keys).first()
        .select(keys + [pl.col("score").alias("post_score"),
                        pl.col("date").alias("post_date")])
    )
    return (
        pre.join(post, on=keys, how="inner")
        .with_columns((pl.col("post_score") - pl.col("pre_score")).alias("change"))
    )


def to_pandas_dates(df_pl):
    df = df_pl.to_pandas()
    for c in ["window_start", "window_end", "pre_date", "post_date"]:
        df[c] = pd.to_datetime(df[c])
    df["pre_lag_days"] = (df["window_start"] - df["pre_date"]).dt.days
    df["post_lag_days"] = (df["post_date"] - df["window_end"]).dt.days
    return df


def summarize_pre_post(df, label, fig_name):
    """Timing, descriptives, normality, Cohen's dz and Wilcoxon test for pre/post."""
    n = len(df)
    print(f"\n===== {label}: pre/post summary (n = {n}) =====")
    print(f"Pre {label} completed on average {df['pre_lag_days'].mean():.1f} days "
          f"(SD = {df['pre_lag_days'].std():.1f}) before window start")
    print(f"Post {label} completed on average {df['post_lag_days'].mean():.1f} days "
          f"(SD = {df['post_lag_days'].std():.1f}) after window end")

    ch = df["change"]
    print(f"Pre:    M = {df['pre_score'].mean():.2f}, SD = {df['pre_score'].std():.2f}")
    print(f"Post:   M = {df['post_score'].mean():.2f}, SD = {df['post_score'].std():.2f}")
    print(f"Change: M = {ch.mean():.2f}, SD = {ch.std():.2f}")

    sw_stat, sw_p = stats.shapiro(ch)
    print(f"Change normality: skew = {stats.skew(ch):.2f}, "
          f"excess kurtosis = {stats.kurtosis(ch):.2f}, "
          f"Shapiro-Wilk W = {sw_stat:.3f}, p = {sw_p:.3g}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(ch, kde=True, ax=axes[0], color="#DECBE4")
    axes[0].set_title(f"Distribution of {label} change scores")
    axes[0].set_xlabel(f"{label} change (post - pre)")
    stats.probplot(ch, dist="norm", plot=axes[1])
    axes[1].set_title(f"Q-Q plot of {label} change scores")
    fig.tight_layout()
    save_fig(fig, fig_name, dpi=200)

    d_z = ch.mean() / ch.std()                       # within-person Cohen's d
    se_d = np.sqrt(1 / n + d_z ** 2 / (2 * n))
    w_stat, w_p = stats.wilcoxon(ch)
    print(f"Cohen's dz = {d_z:.2f}, 95% CI [{d_z - 1.96 * se_d:.2f}, {d_z + 1.96 * se_d:.2f}]")
    print(f"Wilcoxon: W = {w_stat:.0f}, p = {w_p:.3g}")


# ---- stepwise regression + Word table ---------------------------------------
def fit_stepwise(df, label, outcome="change", pretest="pretest_c",
                 engagement="n_distinct_days"):
    """
    M1: pretest + training dose | M2: + age | M3: + baseline difficulty |
    M4: + latent learning factors. Prints summaries, nested F-tests, adj. R2, VIF.
    """
    y = df[outcome]
    factor_cols = [f"Factor{i + 1}" for i in range(N_FACTORS)]
    steps = [
        [pretest, engagement],
        [pretest, engagement, "age_group_c"],
        [pretest, engagement, "age_group_c", "mean_s1_difficulty"],
        [pretest, engagement, "age_group_c", "mean_s1_difficulty"] + factor_cols,
    ]
    models = [sm.OLS(y, sm.add_constant(df[p])).fit() for p in steps]

    for i, m in enumerate(models, start=1):
        print(f"\n=== {label}: Model {i} ===")
        print(m.summary())
        if i > 1:
            print(f"\nComparison {i - 1} vs {i}:\n", anova_lm(models[i - 2], m))

    print(f"\n=== {label}: adjusted R2 by step ===")
    for i, m in enumerate(models, start=1):
        print(f"Model {i}: adj. R2 = {m.rsquared_adj:.4f}")

    X_full = sm.add_constant(df[steps[-1]])
    vif = pd.DataFrame({
        "predictor": X_full.columns,
        "VIF": [variance_inflation_factor(X_full.values, i) for i in range(X_full.shape[1])],
    })
    print(f"\n=== {label}: VIF (Model 4) ===")
    print(vif.to_string(index=False))
    return models


def _model_stats(model, predictor_order):
    params, bse, pvals, ci = model.params, model.bse, model.pvalues, model.conf_int()
    out = {}
    for pred in predictor_order:
        if pred in params.index:
            out[pred] = dict(Estimate=params[pred], SE=bse[pred],
                             CI_low=ci.loc[pred, 0], CI_high=ci.loc[pred, 1],
                             p=pvals[pred])
        else:
            out[pred] = dict(Estimate=np.nan, SE=np.nan, CI_low=np.nan,
                             CI_high=np.nan, p=np.nan)
    return out


def _format_p(p):
    if pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _is_significant(val):
    if val == "":
        return False
    if val == "<0.001":
        return True
    try:
        return float(val) < 0.05
    except ValueError:
        return False


def _table_rows(models, model_names, predictor_order, predictor_labels):
    all_stats = [_model_stats(m, predictor_order) for m in models]
    col_labels = ["Predictors"] + ["Estimates", "std. Error", "CI", "p"] * len(model_names)
    rows = []
    for pred in predictor_order:
        row = [predictor_labels.get(pred, pred)]
        for mi in range(len(models)):
            s = all_stats[mi][pred]
            if pd.isna(s["Estimate"]):
                row += ["", "", "", ""]
            else:
                row += [f"{s['Estimate']:.2f}", f"{s['SE']:.2f}",
                        f"{s['CI_low']:.2f} \u2013 {s['CI_high']:.2f}",
                        _format_p(s["p"])]
        rows.append(row)
    rows.append(["Observations"] + sum([[str(int(m.nobs)), "", "", ""] for m in models], []))
    rows.append(["R\u00b2 / R\u00b2 adjusted"] + sum(
        [[f"{m.rsquared:.3f} / {m.rsquared_adj:.3f}", "", "", ""] for m in models], []))
    return col_labels, rows


def build_table_word(models, model_names, predictor_order, predictor_labels,
                     save_path, font_name="Times New Roman", font_size=8):
    """Editable Word version of the model-comparison table (landscape)."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Cm

    n_models = len(models)
    col_labels, rows = _table_rows(models, model_names, predictor_order, predictor_labels)
    n_cols = len(col_labels)

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.5))

    style = doc.styles["Normal"]
    style.font.name = font_name
    style.font.size = Pt(font_size)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), font_name)

    table = doc.add_table(rows=2 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    align_map = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                 "right": WD_ALIGN_PARAGRAPH.RIGHT}

    def set_cell(cell, text, bold=False, italic=False, align="right"):
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.alignment = align_map[align]
        run = p.add_run(text)
        run.bold, run.italic = bold, italic
        run.font.name = font_name
        run.font.size = Pt(font_size)

    def set_border(cell, **edges):
        tcPr = cell._tc.get_or_add_tcPr()
        borders = tcPr.find(qn("w:tcBorders"))
        if borders is None:
            borders = OxmlElement("w:tcBorders")
            tcPr.append(borders)
        for edge, sz in edges.items():
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))   # eighths of a point
            el.set(qn("w:color"), "000000")
            borders.append(el)

    # header row 0: merged model names; row 1: column labels
    set_cell(table.cell(0, 0), "", align="left")
    for mi, mname in enumerate(model_names):
        merged = table.cell(0, 1 + 4 * mi).merge(table.cell(0, 4 + 4 * mi))
        set_cell(merged, mname, bold=True, align="center")
    for ci, lab in enumerate(col_labels):
        set_cell(table.cell(1, ci), lab, italic=True, align="left" if ci == 0 else "right")

    # body (significant p-values in bold)
    p_cols = [1 + 4 * mi + 3 for mi in range(n_models)]
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            set_cell(table.cell(2 + ri, ci), val,
                     bold=(ci in p_cols and _is_significant(val)),
                     align="left" if ci == 0 else "right")

    # rules: top, under header, above summary rows, bottom
    last = len(table.rows) - 1
    obs_idx = 2 + len(rows) - 2
    for ci in range(n_cols):
        set_border(table.cell(0, ci), top=12)
        set_border(table.cell(1, ci), bottom=8)
        set_border(table.cell(obs_idx, ci), top=8)
        set_border(table.cell(last, ci), bottom=8)

    # column widths
    usable = sec.page_width - sec.left_margin - sec.right_margin
    rel = [0.30] + [0.18, 0.15, 0.24, 0.17] * n_models
    widths = [int(usable * w / sum(rel)) for w in rel]
    for ci, w in enumerate(widths):
        table.columns[ci].width = w
        for r in table.rows[1:]:
            r.cells[ci].width = w
    for mi in range(n_models):
        table.cell(0, 1 + 4 * mi).width = sum(widths[1 + 4 * mi: 5 + 4 * mi])
    table.cell(0, 0).width = widths[0]

    # tight cell margins so numbers do not wrap
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "40")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    table._tbl.tblPr.append(mar)

    # summary rows: value spans Estimates + std. Error columns
    for ri in (obs_idx, last):
        for mi in range(n_models):
            a = table.cell(ri, 1 + 4 * mi)
            txt = a.text
            set_cell(a.merge(table.cell(ri, 2 + 4 * mi)), txt, align="right")

    doc.save(save_path)
    print(f"Saved to {save_path}")


def run_outcome_models(outcome_pd, age_df, factor_df, baseline_df, engagement_df,
                       label, table_path, csv_path):
    """Merge predictors, fit the 4 stepwise models, write the Word table."""
    df = (
        outcome_pd[["uid", "pre_score", "post_score", "change"]]
        .merge(age_df[["uid", "age_group_c"]], on="uid", how="inner")
        .merge(factor_df, on="uid", how="inner")
        .merge(baseline_df[["uid", "mean_s1_difficulty"]], on="uid", how="inner")
        .merge(engagement_df, on="uid", how="inner")
    )
    df["pretest_c"] = df["pre_score"] - df["pre_score"].mean()
    df.to_csv(csv_path, index=False)

    models = fit_stepwise(df, label)

    predictor_order = (["const", "pretest_c", "n_distinct_days", "age_group_c",
                        "mean_s1_difficulty"]
                       + [f"Factor{i + 1}" for i in range(N_FACTORS)])
    predictor_labels = {
        "const": "(Intercept)",
        "pretest_c": f"pre {label} c",
        "n_distinct_days": "training dose",
        "age_group_c": "age category c5",
        "mean_s1_difficulty": "baseline training mean (session 1)",
    }
    model_names = [
        f"Model 1: Pre{label} + Training Dose",
        "Model 2: + Age Category",
        "Model 3: + Baseline Training Mean\n(Session 1)",
        "Model 4: + Latent Learning Factors",
    ]
    build_table_word(models, model_names, predictor_order, predictor_labels, table_path)
    return df, models



# =============================================================================
# 1. LOAD DATA AND RESTRICT TO ADULTS (age categories 2-8)
# =============================================================================
data = pd.read_csv("subject_task_difficulty_first12sess_v3.csv")

age_info = pd.read_csv("yob_info.csv")
age_info = age_info[~age_info["year_of_birth"].isin([0, 1])]
age_info.to_csv(OUT_DIR / "yob_info_adults.csv", index=False)

data = (
    data[data["uid"].isin(age_info["uid"])]
    .merge(age_info[["uid", "year_of_birth"]], on="uid", how="left")
)
data.to_csv(OUT_DIR / "subject_task_difficulty_first12sess_v3_agefiltered.csv", index=False)

included_uids = data["uid"].unique().tolist()
N_SAMPLE = len(data)


# =============================================================================
# 2. DESCRIPTIVES
# =============================================================================
# ---- 2.1 Age distribution ---------------------------------------------------
counts = data["year_of_birth"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(counts.index.astype(str), counts.values, color=plt.cm.Pastel1.colors)
ax.set_xlabel("Age Category")
ax.set_ylabel("Count")
clean_spines(ax)
for side in ["left", "bottom"]:
    ax.spines[side].set_color("#cccccc")
    ax.spines[side].set_linewidth(0.8)
for bar in bars:
    ax.annotate(f"{bar.get_height()}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9)
fig.tight_layout()
save_fig(fig, "age_distribution.png")

# ---- 2.2 Missingness --------------------------------------------------------
# NOTE: descriptives use ALL task columns (incl. EXCLUDE_TASKS); analyses below
# use score_cols, which drops them.
all_session_cols = [c for c in data.columns if "_Sess" in c]
parsed = pd.DataFrame({
    "col": all_session_cols,
    "task": [c.split("_Sess")[0] for c in all_session_cols],
    "session": [int(c.split("_Sess")[1]) for c in all_session_cols],
})
parsed["missing_pct"] = data[all_session_cols].isna().mean().to_numpy() * 100

missing_mat = (parsed.pivot(index="task", columns="session", values="missing_pct")
               .fillna(0))
tasks_all = missing_mat.index.tolist()
sessions = missing_mat.columns.tolist()
missing_pct = missing_mat.to_numpy()

cmap_missing = LinearSegmentedColormap.from_list(
    "missing_cmap", ["#2ca25f", "#a6d96a", "#fee08b", "#fdae61", "#f46d43", "#d73027"], N=256)

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(missing_pct, aspect="auto", cmap=cmap_missing, vmin=0, vmax=100)
ax.set_xticks(np.arange(len(sessions)))
ax.set_xticklabels(sessions, fontsize=12)
ax.set_yticks(np.arange(len(tasks_all)))
ax.set_yticklabels(tasks_all, fontsize=12)
ax.set_xlabel("Training Session", fontsize=14)
ax.set_ylabel("Task", fontsize=14)
ax.set_title(f"Missing Data Pattern Across Tasks and Sessions (n = {N_SAMPLE:,})\n"
             "Darker red = more missing data",
             fontsize=15, loc="left", pad=15, fontweight="bold")
for i in range(missing_pct.shape[0]):
    for j in range(missing_pct.shape[1]):
        val = missing_pct[i, j]
        ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=10,
                color="white" if val >= 80 else "black")
ax.set_xticks(np.arange(-0.5, len(sessions), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(tasks_all), 1), minor=True)
ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
ax.tick_params(which="minor", bottom=False, left=False)
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cbar.set_label("% Missing", fontsize=14)
cbar.set_ticks([0, 25, 50, 75, 100])
fig.tight_layout()
save_fig(fig, "missing_data_heatmap.png", dpi=200)

n_missing = data[all_session_cols].isna().sum().sum()
n_total = data[all_session_cols].size
print(f"Overall missingness: {n_missing}/{n_total} ({100 * n_missing / n_total:.1f}%)")
print(parsed.groupby("session")["missing_pct"].mean())
print(parsed.groupby("task")["missing_pct"].agg(["mean", "min", "max"])
      .sort_values("mean", ascending=False))
print("Cell-wise missingness: min =", missing_pct.min(), "max =", missing_pct.max(),
      "median =", np.median(missing_pct),
      "IQR =", np.percentile(missing_pct, [25, 75]))
describe_series(data[all_session_cols].isna().sum(axis=1), "Missing task-sessions per person")

# ---- 2.3 Training engagement -------------------------------------------------
task_of_col = parsed["task"].to_numpy()
played_all = data[all_session_cols].notna().T.groupby(task_of_col).any().T   # person x task

describe_series(played_all.sum(axis=1), "Number of trained tasks per participant")
describe_series(data[all_session_cols].notna().sum(axis=1),
                "Completed training activities (task-sessions) per participant")

task_summary = pd.DataFrame({
    "participants": played_all.sum(),
    "percent": played_all.mean() * 100,
}).sort_values("participants", ascending=False)
print(task_summary)

# Session depth: last completed session per attempted task
depths = []
for task in tasks_all:
    cols = sorted(parsed.loc[parsed["task"] == task, "col"],
                  key=lambda c: int(c.split("Sess")[-1]))
    obs = data[cols].notna().to_numpy()
    attempted = obs.any(axis=1)
    last_session = obs.shape[1] - obs[attempted][:, ::-1].argmax(axis=1)
    depths.extend(last_session.tolist())
describe_series(pd.Series(depths), "Session depth (last completed session per attempted task)")

# =============================================================================
# 3. NORMALISE SCORES BY THE SD OF EACH TASK'S FIRST SESSION
# =============================================================================

score_cols = [
    c for c in data.columns
    if "_Sess" in c and not any(c.startswith(f"{t}_") for t in EXCLUDE_TASKS)
]

long_data = (
    data.melt(id_vars="uid", value_vars=score_cols,
              var_name="task_session", value_name="score")
    .assign(
        task=lambda d: d["task_session"].str.split("_Sess").str[0],
        session=lambda d: d["task_session"].str.split("_Sess").str[1].astype(int),
    )
    .drop(columns="task_session")
)


first_session = long_data.groupby("task")["session"].transform("min")
std_first = (long_data[long_data["session"] == first_session]
             .groupby("task")["score"].std(ddof=1))

long_data_norm = long_data.assign(
    std_first=long_data["task"].map(std_first),
    score_norm=lambda d: d["score"] / d["task"].map(std_first),
)

long_data_norm["task_session"] = (
    long_data_norm["task"] + "_Sess" + long_data_norm["session"].astype(str)
)
data_norm = (
    long_data_norm
    .pivot(index="uid", columns="task_session", values="score_norm")
    .reset_index()
)
data_norm.columns.name = None
norm_cols = [c for c in data_norm.columns if c != "uid"]

# Per-user baseline: mean normalised score in session 1 across tasks
s1_cols = [c for c in norm_cols if c.endswith("_Sess1")]
baseline_df = data_norm[["uid"]].assign(mean_s1_difficulty=data_norm[s1_cols].mean(axis=1))

# =============================================================================
# 4. TRAINING-TRAJECTORY FIGURES
# =============================================================================

fig, ax = plt.subplots(figsize=(12, 8))
sns.lineplot(data=long_data_norm, x="session", y="score_norm", hue="task",
             estimator="mean", errorbar=("ci", 95), marker="o", ax=ax)
ax.set_xlabel("Session")
ax.set_ylabel("Normalized task performance score")
ax.set_title("Training trajectories across sessions (mean ± 95% CI)")
ax.set_xticks(sorted(long_data_norm["session"].unique()))
ax.legend(bbox_to_anchor=(0.5, -0.25), loc="upper center", ncol=6, frameon=True)
fig.tight_layout()
fig.subplots_adjust(bottom=0.35)
save_fig(fig, "training_trajectories_all_tasks.png", dpi=200)

# The long tables are not needed below (section 5 works on the wide matrix)
del long_data, long_data_norm

# =============================================================================
# 5. TRAIN/TEST SPLIT AND PPCA MODEL SELECTION
# =============================================================================
# Works directly on the wide matrix data_norm (no long-format merge/pivot).
N_LEAVE_OUT = 1                       # tasks held out per participant

# ---- 5.1 Participant x task-session matrix (writable copy; PPCA.fit modifies
#      its input). Columns are renamed "<Task>_session<N>" and string-sorted.
cols_raw = [c for c in data_norm.columns if c != "uid"]
names = np.array([c.replace("_Sess", "_session") for c in cols_raw])
order = np.argsort(names, kind="stable")

train_cols = pd.Index(names[order])
X_all = np.array(data_norm[cols_raw], dtype=float)[:, order]
train_col_task = np.array([c.split("_session")[0] for c in train_cols])
task_names = np.unique(train_col_task)
task_cols = {t: np.where(train_col_task == t)[0] for t in task_names}

# participant x task: any score in that task?
has_training = np.column_stack(
    [~np.isnan(X_all[:, task_cols[t]]).all(axis=1) for t in task_names])

# ---- 5.2 Leave-one-task-out: one randomly chosen trained task per participant
istraining = has_training.copy()
istest = np.zeros_like(istraining)

np.random.seed(SEED)
for i in range(istraining.shape[0]):
    played = np.flatnonzero(istraining[i])
    if len(played) >= N_LEAVE_OUT:
        picked = np.random.choice(played, N_LEAVE_OUT, replace=False)
        istraining[i, picked] = False
        istest[i, picked] = True

# ---- 5.3 Train matrix (all participants, held-out task masked) and test matrix
#      (only participants with a held-out task, only held-out entries observed)
X_train = X_all.copy()
X_test = np.full_like(X_all, np.nan)
for t_idx, t in enumerate(task_names):
    rows = np.flatnonzero(istest[:, t_idx])
    block = np.ix_(rows, task_cols[t])
    X_test[block] = X_all[block]
    X_train[block] = np.nan
X_test = X_test[istest.any(axis=1)]


# ---- 5.4 PPCA: R2 on observed entries for 2-12 components
def r2_masked(obs, rec):
    mask = ~np.isnan(obs)
    ss_res = np.nansum(((obs - rec)[mask]) ** 2)
    ss_tot = np.nansum((obs[mask] - np.nanmean(obs[mask])) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-12)


r2_train, r2_test, fitted_ppca = [], [], {}
for n in N_COMPONENTS_RANGE:
    print(f"\nRunning PPCA with {n} components...")
    t0 = time.time()
    ppca = PPCA(n_components=n, max_iter=100, min_obs=1, random_state=SEED)
    ppca.fit(X_train)
    fitted_ppca[n] = ppca
    r2_train.append(r2_masked(X_train, ppca.inverse_transform(ppca.transform(X_train))))
    r2_test.append(r2_masked(X_test, ppca.inverse_transform(ppca.transform(X_test))))
    print(f"Time for {n} components: {time.time() - t0:.3f} seconds")

# ---- 5.5 R2 curves
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(list(N_COMPONENTS_RANGE), r2_train, "o-", label="Train R²")
ax.plot(list(N_COMPONENTS_RANGE), r2_test, "s-", label="Test R²")
ax.set_xlabel("Number of Components")
ax.set_ylabel("R²")
ax.set_xticks(list(N_COMPONENTS_RANGE))
ax.set_title("PPCA - using NN data")
ax.legend()
ax.grid(True)
save_fig(fig, "ppca_r2_curves.png")


# =============================================================================
# 6. HOLD-OUT PREDICTION OF TASK TRAJECTORIES (OBSERVED VS. WITHHELD)
# =============================================================================
OBS_CSV = OUT_DIR / "df_obs_alltasks_2026.csv"
WH_CSV = OUT_DIR / "df_wh_alltasks_2026.csv"

if RECOMPUTE_HOLDOUT or not (OBS_CSV.exists() and WH_CSV.exists()):
    X_full = np.array(data_norm[norm_cols], dtype=float)   # writable copy for PPCA.fit
    col_task = np.array([c.split("_Sess")[0] for c in norm_cols])
    tasks_unique = sorted(set(col_task))

    task_iqr = {}
    for task in tasks_unique:
        vals = X_full[:, col_task == task].ravel()
        vals = vals[~np.isnan(vals)]
        task_iqr[task] = np.percentile(vals, 75) - np.percentile(vals, 25) if len(vals) else 1.0

    # "Observed": reconstruction from the complete data; independent of task and
    # hold-out set, so it is fitted once per number of components.
    obs_recon = {}
    for n_comp in N_COMPONENTS_RANGE:
        m = PPCA(n_components=n_comp, max_iter=PPCA_MAX_ITER_HOLDOUT, random_state=SEED)
        m.fit(X_full)
        obs_recon[n_comp] = m.inverse_transform(m.transform(X_full))

    results_obs, results_wh = [], []
    overall_start = time.time()
    for task in tasks_unique:
        print(f"\n=== Processing task: {task} ===")
        idx_task = np.where(col_task == task)[0]
        subj_idxs = np.where(~np.isnan(X_full[:, idx_task]).all(axis=1))[0].tolist()
        if len(subj_idxs) < HOLDOUT_SIZE:
            print(f"Skipping {task}: not enough subjects.")
            continue

        random.seed(SEED)
        holdout_sets = [np.array(random.sample(subj_idxs, HOLDOUT_SIZE))
                        for _ in range(K_HOLDOUTS)]

        for n_comp in N_COMPONENTS_RANGE:
            for h_idx, holdout in enumerate(holdout_sets):
                true_vals = X_full[holdout][:, idx_task]
                valid = ~np.isnan(true_vals)

                # observed
                pred_obs = obs_recon[n_comp][holdout][:, idx_task]
                results_obs.append({
                    "task": task, "holdout_idx": h_idx, "n_components": n_comp,
                    "normalized_mae": np.nanmean(np.abs(true_vals[valid] - pred_obs[valid]))
                                      / task_iqr[task]})

                # withheld: mask the task for the hold-out subjects and re-fit
                X_masked = X_full.copy()
                X_masked[holdout[:, None], idx_task] = np.nan
                m = PPCA(n_components=n_comp, max_iter=PPCA_MAX_ITER_HOLDOUT, random_state=SEED)
                m.fit(X_masked)
                pred_wh = m.inverse_transform(m.transform(X_masked))[holdout][:, idx_task]
                results_wh.append({
                    "task": task, "holdout_idx": h_idx, "n_components": n_comp,
                    "normalized_mae": np.nanmean(np.abs(true_vals[valid] - pred_wh[valid]))
                                      / task_iqr[task]})
        print(f"=== Finished task {task} (elapsed {time.time() - overall_start:.0f} s) ===")

    pd.DataFrame(results_obs).to_csv(OBS_CSV, index=False)
    pd.DataFrame(results_wh).to_csv(WH_CSV, index=False)

df_obs = pd.read_csv(OBS_CSV)
df_wh = pd.read_csv(WH_CSV)
df_obs = df_obs[~df_obs["task"].isin(EXCLUDE_TASKS)]
df_wh = df_wh[~df_wh["task"].isin(EXCLUDE_TASKS)]

summ_obs = df_obs.groupby("n_components")["normalized_mae"].agg(["mean", "sem"]).fillna(0)
summ_wh = df_wh.groupby("n_components")["normalized_mae"].agg(["mean", "sem"]).fillna(0)

fig, ax = plt.subplots(figsize=(7, 5))
for summ, lab, marker in [(summ_wh, "Withheld", "o-"), (summ_obs, "Observed", "s-")]:
    ax.plot(summ.index, summ["mean"], marker, label=lab)
    ax.fill_between(summ.index, summ["mean"] - summ["sem"], summ["mean"] + summ["sem"],
                    alpha=0.25)
ax.set_xlabel("Number of latent components")
ax.set_ylabel("Normalized MAE (MAE / IQR)")
ax.set_title("Predictive Model Performance (Observed vs Withheld)")
ax.set_xticks(list(summ_wh.index))
ax.legend()
fig.tight_layout()
save_fig(fig, "prediction.png")

# =============================================================================
# 7. FACTOR LOADINGS
# =============================================================================
S = ppca.loadings_.T[:N_FACTORS]               # factors x (task-sessions)
factor_scores = ppca.get_factor_scores(
    return_dataframe=True, sample_index=data_norm["uid"].to_numpy())

M, unique_tasks = build_loading_matrix(S, train_cols, N_FACTORS)   # tasks x (7*12)
loading_vmax = np.nanmax(np.abs(M))

# 7.1 Loadings heatmap (task order alphabetical)
plot_block_heatmap(
    M, unique_tasks, "ppca_loadings_heatmap.png",
    f"Task Session Loadings for First {N_FACTORS} PPCA Components",
    "Loading", loading_vmax, LOADING_THRESHOLD, f"* |loading| ≥ {LOADING_THRESHOLD}")

# 7.2 Task domains (for colouring) and hierarchical clustering of tasks
feat_df = pd.read_csv("taskfeatures_neuronation_20251218.csv", header=1)
feat_df = feat_df[~feat_df["game_name"].str.strip().isin(EXCLUDE_TASKS)]
task_area_map = dict(zip(feat_df["game_name"].str.strip(),
                         feat_df["primary_area_original"].str.strip()))
unique_areas = sorted(set(task_area_map.values()))
area_color_map = dict(zip(unique_areas, sns.color_palette("Set2", n_colors=len(unique_areas))))

task_linkage = linkage(np.nan_to_num(M), method="ward", metric="euclidean")

fig, ax = plt.subplots(figsize=(16, 14))
ddata = dendrogram(task_linkage, labels=unique_tasks, orientation="left",
                   leaf_font_size=13, ax=ax)
leaf_colors = [area_color_map.get(task_area_map.get(unique_tasks[i]), (0.8, 0.8, 0.8))
               for i in ddata["leaves"]]
ax.yaxis.tick_left()
ax.set_ylabel("Tasks", fontsize=14)
ax.yaxis.set_label_position("right")
for y, color in zip(ax.get_yticks(), leaf_colors):
    ax.add_patch(plt.Rectangle((-0.3, y - 0.4), 0.05, 0.95, color=color, clip_on=False))
ax.set_xlim(0, 1.3)
ax.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in area_color_map.items()],
          loc="upper right", bbox_to_anchor=(0.98, 1.00), title="Primary Task Domains",
          frameon=True, fancybox=True, fontsize=12)
ax.set_title("Hierarchical Clustering of Tasks with Primary Domain Colors", fontsize=14)
ax.set_xlabel("Distance", fontsize=14)
fig.tight_layout()
save_fig(fig, "ppca_loadings_hierarchical_clustering.png")

# 7.3 Loadings heatmap, rows ordered by clustering
order = leaves_list(task_linkage)[::-1]
plot_block_heatmap(
    M[order], [unique_tasks[i] for i in order], "ppca_loadings_heatmap_clustered.png",
    f"Clustered Task Session Loadings (Factors 1-{N_FACTORS})",
    "Loading", loading_vmax, LOADING_THRESHOLD, f"* |loading| ≥ {LOADING_THRESHOLD}")

# 7.4 Mean loading trajectory per factor (mean ± SEM across tasks)
loads = M.reshape(M.shape[0], N_FACTORS, N_SESSIONS)            # tasks x factors x sessions
factor_colors = ["#377eb8", "#e41a1c", "#4daf4a", "#984ea3", "#ff7f00", "#f781bf", "#a65628"]
fig, axes = plt.subplots(2, 4, figsize=(24, 10), sharex=True)
axes = axes.flatten()
x_sessions = np.arange(1, N_SESSIONS + 1)
for f in range(N_FACTORS):
    mean_load = np.nanmean(loads[:, f, :], axis=0)
    sem_load = stats.sem(loads[:, f, :], axis=0, nan_policy="omit")
    ax = axes[f]
    ax.plot(x_sessions, mean_load, color=factor_colors[f], linewidth=3)
    ax.fill_between(x_sessions, mean_load - sem_load, mean_load + sem_load,
                    color=factor_colors[f], alpha=0.20, edgecolor="none")
    ax.set_title(f"Factor {f + 1}", fontsize=16, fontweight="bold", pad=15)
    ax.set_xticks(x_sessions)
    ax.grid(False)
    ax.tick_params(axis="both", which="major", labelsize=16, length=6, width=1.5)
    if f % 4 == 0:
        ax.set_ylabel("Mean Loading Across Tasks", fontsize=18)
    if f >= 4:
        ax.set_xlabel("Stage of Practice (Session)", fontsize=18)
axes[7].set_visible(False)
fig.suptitle("Factor Loading Structure Across Stages of Practice",
             fontsize=22, fontweight="bold", y=1.02)
fig.tight_layout()
save_fig(fig, "ppca_factor_loadings_by_session.png")

# 7.5 Promax-rotated solution: loadings heatmap, task clustering, clustered heatmap
# Factor 1 stays unrotated; factors 2-N are rotated obliquely (promax). Uses the
# N_FACTORS-component model fitted in section 5.4.
ppca_final = fitted_ppca[N_FACTORS]
W = np.asarray(ppca_final.loadings_)                   # (task-sessions) x factors
assert W.shape[1] == N_FACTORS
T = np.eye(N_FACTORS)
T[1:, 1:] = promax(W[:, 1:])
T_inv = np.linalg.inv(T)
S_rot = (W @ T).T                                      # factors x (task-sessions)

# Factor correlations implied by the oblique rotation (assumes unit-variance scores)
factor_corr = pd.DataFrame(T_inv @ T_inv.T,
                           index=range(1, N_FACTORS + 1), columns=range(1, N_FACTORS + 1))
print("\nFactor correlations (promax rotation):")
print(factor_corr.round(2))
factor_corr.round(3).to_csv(OUT_DIR / "factor_correlations_promax.csv")

M_rot, rot_tasks = build_loading_matrix(S_rot, train_cols, N_FACTORS)
rot_vmax = np.nanmax(np.abs(M_rot))

# 7.4.1 Rotated loadings heatmap (task order alphabetical)
plot_block_heatmap(
    M_rot, rot_tasks, "ppca_loadings_rotated_heatmap.png",
    f"Task Session Loadings for First {N_FACTORS} Rotated PPCA Components",
    "Loading", rot_vmax, LOADING_THRESHOLD, f"* |loading| ≥ {LOADING_THRESHOLD}")

# 7.4.2 Hierarchical clustering of tasks (rotated loadings)
rot_linkage = linkage(np.nan_to_num(M_rot), method="ward", metric="euclidean")
fig, ax = plt.subplots(figsize=(16, 14))
ddata = dendrogram(rot_linkage, labels=rot_tasks, orientation="left",
                   leaf_font_size=13, ax=ax)
leaf_colors = [area_color_map.get(task_area_map.get(rot_tasks[i]), (0.8, 0.8, 0.8))
               for i in ddata["leaves"]]
ax.yaxis.tick_left()
ax.set_ylabel("Tasks", fontsize=14)
ax.yaxis.set_label_position("right")
for y, color in zip(ax.get_yticks(), leaf_colors):
    ax.add_patch(plt.Rectangle((-0.3, y - 0.4), 0.05, 0.95, color=color, clip_on=False))
ax.set_xlim(0, 1.3)
ax.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in area_color_map.items()],
          loc="upper right", bbox_to_anchor=(0.98, 1.00), title="Primary Task Domains",
          frameon=True, fancybox=True, fontsize=12)
ax.set_title("Hierarchical Clustering of Tasks with Primary Domain Colors (Rotated)", fontsize=14)
ax.set_xlabel("Distance", fontsize=14)
fig.tight_layout()
save_fig(fig, "ppca_loadings_rotated_hierarchical_clustering.png")

# 7.4.3 Rotated loadings heatmap, rows ordered by clustering
rot_order = leaves_list(rot_linkage)[::-1]
plot_block_heatmap(
    M_rot[rot_order], [rot_tasks[i] for i in rot_order], "ppca_loadings_rotated_heatmap_clustered.png",
    f"Clustered Task Session Loadings (Rotated Factors 1-{N_FACTORS})",
    "Loading", rot_vmax, LOADING_THRESHOLD, f"* |loading| ≥ {LOADING_THRESHOLD}")


# =============================================================================
# 8. LOADINGS VS. MANUALLY CODED TASK (PROCESS) FEATURES
# =============================================================================
feature_cols = feat_df.columns[7:35].tolist()[:N_PROCESS_FEATURES]   # process features
feat_by_task = (feat_df.assign(game_name=feat_df["game_name"].str.strip())
                .set_index("game_name")[feature_cols])
common_tasks = [t for t in unique_tasks if t in feat_by_task.index]
M_aligned = M[[unique_tasks.index(t) for t in common_tasks]]
F_aligned = feat_by_task.loc[common_tasks].to_numpy(dtype=float)

# Pearson r between each feature and each task-session loading column
cf = np.full((len(feature_cols), M.shape[1]), np.nan)   # NaN = not computable
for f_idx in range(len(feature_cols)):
    for col_idx in range(M.shape[1]):
        mask = ~np.isnan(M_aligned[:, col_idx]) & ~np.isnan(F_aligned[:, f_idx])
        if mask.sum() > 2:
            cf[f_idx, col_idx], _ = stats.pearsonr(M_aligned[mask, col_idx],
                                                   F_aligned[mask, f_idx])

feature_labels = [clean_label(c) for c in feature_cols]
assert len(feature_labels) == cf.shape[0]

# 8.1 Heatmap, original feature order
plot_block_heatmap(
    cf, feature_labels, "correlations_factors_processfeatures.png",
    "Correlations Between Latent Factor Loadings and Process Features",
    "Pearson Correlation (r)", 0.6, CORR_THRESHOLD, f"* |r| ≥ {CORR_THRESHOLD}",
    fig_width=16, title_size=16, heavy_lw=2.5)

# 8.2 Hierarchical clustering of features (Ward; NaN set to 0 for clustering only)
feat_linkage = linkage(np.nan_to_num(cf), method="ward", metric="euclidean")
fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(feature_labels) + 2)))
ddata = dendrogram(feat_linkage, labels=feature_labels, orientation="right",
                   leaf_font_size=12, ax=ax, color_threshold=0, above_threshold_color="black")
ax.set_title("Hierarchical Clustering of Process Task Features\n"
             "(Based on Feature-Loading Correlations)", pad=20, fontsize=14, fontweight="bold")
ax.set_xlabel("Distance", fontsize=12)
ax.set_ylabel("Task Features", fontsize=12)
ax.yaxis.tick_left()
ax.tick_params(axis="y", pad=10)
ax.set_xlim(left=0)
fig.tight_layout()
save_fig(fig, "correlations_factors_processfeatures_dendrogram.png")

# 8.3 Heatmap, rows ordered by clustering
feat_order = ddata["leaves"][::-1]
plot_block_heatmap(
    cf[feat_order], [feature_labels[i] for i in feat_order],
    "correlations_factors_processfeatures_clustered.png",
    "Correlations Between Latent Factors and Process Task Features\n(Clustered)",
    "Pearson Correlation (r)", 0.6, CORR_THRESHOLD, f"* |r| ≥ {CORR_THRESHOLD}",
    fig_width=16, title_size=16, heavy_lw=2.5)

feature_cols = feat_df.columns[7:35].tolist()[:N_PROCESS_FEATURES]   # process features
feat_by_task = (feat_df.assign(game_name=feat_df["game_name"].str.strip())
                .set_index("game_name")[feature_cols])
feature_labels = [clean_label(c) for c in feature_cols]


def process_feature_figures(M_sol, tasks_sol, tag, kind):
    """Figures 8.1-8.3 for one solution (tag: '' or 'rotated_'); returns the r matrix."""
    common_tasks = [t for t in tasks_sol if t in feat_by_task.index]
    M_aligned = M_sol[[tasks_sol.index(t) for t in common_tasks]]
    F_aligned = feat_by_task.loc[common_tasks].to_numpy(dtype=float)

    # Pearson r between each feature and each task-session loading column
    cf_sol = np.full((len(feature_cols), M_sol.shape[1]), np.nan)   # NaN = not computable
    for f_idx in range(len(feature_cols)):
        for col_idx in range(M_sol.shape[1]):
            mask = ~np.isnan(M_aligned[:, col_idx]) & ~np.isnan(F_aligned[:, f_idx])
            if mask.sum() > 2:
                cf_sol[f_idx, col_idx], _ = stats.pearsonr(M_aligned[mask, col_idx],
                                                           F_aligned[mask, f_idx])
    assert len(feature_labels) == cf_sol.shape[0]

    # 8.1 Heatmap, original feature order
    plot_block_heatmap(
        cf_sol, feature_labels, f"correlations_factors_{tag}processfeatures.png",
        f"Correlations Between {kind}Latent Factor Loadings and Process Features",
        "Pearson Correlation (r)", 0.6, CORR_THRESHOLD, f"* |r| ≥ {CORR_THRESHOLD}",
        fig_width=16, title_size=16, heavy_lw=2.5)

    # 8.2 Hierarchical clustering of features (Ward; NaN set to 0 for clustering only)
    feat_linkage = linkage(np.nan_to_num(cf_sol), method="ward", metric="euclidean")
    fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(feature_labels) + 2)))
    ddata = dendrogram(feat_linkage, labels=feature_labels, orientation="right",
                       leaf_font_size=12, ax=ax, color_threshold=0, above_threshold_color="black")
    ax.set_title("Hierarchical Clustering of Process Task Features\n"
                 f"(Based on {kind}Feature-Loading Correlations)", pad=20, fontsize=14,
                 fontweight="bold")
    ax.set_xlabel("Distance", fontsize=12)
    ax.set_ylabel("Task Features", fontsize=12)
    ax.yaxis.tick_left()
    ax.tick_params(axis="y", pad=10)
    ax.set_xlim(left=0)
    fig.tight_layout()
    save_fig(fig, f"correlations_factors_{tag}processfeatures_dendrogram.png")

    # 8.3 Heatmap, rows ordered by clustering
    feat_order = ddata["leaves"][::-1]
    plot_block_heatmap(
        cf_sol[feat_order], [feature_labels[i] for i in feat_order],
        f"correlations_factors_{tag}processfeatures_clustered.png",
        f"Correlations Between {kind}Latent Factors and Process Task Features\n(Clustered)",
        "Pearson Correlation (r)", 0.6, CORR_THRESHOLD, f"* |r| ≥ {CORR_THRESHOLD}",
        fig_width=16, title_size=16, heavy_lw=2.5)
    return cf_sol


# Unrotated loadings (as before) and promax-rotated loadings
cf = process_feature_figures(M, unique_tasks, "", "")
cf_rot = process_feature_figures(M_rot, rot_tasks, "rotated_", "Rotated ")
pd.DataFrame(cf_rot, index=feature_labels).to_csv(OUT_DIR / "correlations_rotated_loadings_processfeatures.csv")

# =============================================================================
# SHARED PREDICTORS FOR THE TRANSFER OUTCOMES
# =============================================================================
factor_df = factor_scores.iloc[:, :N_FACTORS].copy()
factor_df.columns = [f"Factor{i + 1}" for i in range(N_FACTORS)]
factor_df.insert(0, "uid", factor_df.index.to_numpy())
factor_df = factor_df.reset_index(drop=True)

selected_windows = (
    pl.from_pandas(pd.read_csv("selected_windows_v3.csv"))
    .with_columns(pl.col("window_start").str.to_date(),
                  pl.col("window_end").str.to_date())
)

# Training dose: distinct calendar days with any training inside the user's window
engagement_df = selected_windows.select(["uid", "n_distinct_days"]).to_pandas()

# =============================================================================
# 9. TRANSFER OUTCOME 1: COGNITIVE FAILURES QUESTIONNAIRE (CFQ)
# =============================================================================
CFQ_ITEM_IDS = list(range(10001, 10026))
cfq_df = pl.read_parquet("cfq_df_v3.parquet")

cfq_included = (
    cfq_df.filter(pl.col("uid").is_in(included_uids))
    .select(["year_of_birth", "uid", "workoutid", "workout_type", "result", "inserted"])
    .with_columns(pl.col("inserted").cast(pl.Date).alias("cfq_date"))
)

# One total score per user and day (first answer per item and day)
cfq_daily = (
    cfq_included
    .filter(pl.col("workoutid").is_in(CFQ_ITEM_IDS))
    .sort(["uid", "cfq_date", "workoutid", "inserted"])
    .unique(subset=["uid", "cfq_date", "workoutid"], keep="first")
    .group_by(["uid", "cfq_date"])
    .agg(pl.col("result").sum().alias("score"))
    .rename({"cfq_date": "date"})
)

windows_cfq = pair_pre_post(selected_windows, cfq_daily)
windows_cfq.write_csv(str(OUT_DIR / "windows_cfq_final.csv"))
cfq_pd = to_pandas_dates(windows_cfq)
N_CFQ = len(cfq_pd)

summarize_pre_post(cfq_pd, "CFQ", "cfq_change_distribution.png")

cfq_age = (cfq_included.select(["uid", "year_of_birth"])
           .unique(subset=["uid"]).to_pandas()
           .assign(age_group_c=lambda d: d["year_of_birth"] - 5))

cfq_model_df, cfq_models = run_outcome_models(
    cfq_pd, cfq_age, factor_df, baseline_df, engagement_df, label="CFQ",
    table_path=str(OUT_DIR / "model_comparison_CFQ_table.docx"),
    csv_path=OUT_DIR / "predictors_df_cfq.csv")

# =============================================================================
# 10. TRANSFER OUTCOME 2: ASSESSMENTS (RPM = workoutid 1133)
# =============================================================================
# Only assessments that are NOT themselves training tasks (near transfer)
WORKOUT_MAP = {
    1021: "PathFinder", 1005: "Rotator", 1013: "FormFusion", 1025: "QuantumLeap",
    1111: "DigitSymbolSubstitution", 1132: "TrailMakingTest",
    1133: "RavensProgressiveMatrices", 1134: "WordSymbolMemory",
    1234: "WordSymbolMemoryDelayed",
}
KEEP_WORKOUT_IDS = [1132, 1111, 1133, 1134, 1234]
RPM_ID = 1133
BINARY_WORKOUTS = [1111, 1134, 1234]

assess_df = (
    pl.read_parquet("assessment_df_v3.parquet")
    .filter(pl.col("uid").is_in(included_uids))
    .with_columns(pl.col("workoutid")
                  .replace_strict(WORKOUT_MAP, default=pl.col("workout_name"))
                  .alias("workout_name"))
)

# One value per user/task/day (mean if several entries on the same day)
assess_daily = (
    assess_df
    .filter(pl.col("workoutid").is_in(KEEP_WORKOUT_IDS))
    .with_columns(pl.col("inserted").cast(pl.Date).alias("date"))
    .group_by(["uid", "workoutid", "workout_name", "date"])
    .agg(pl.col("meandifficulty").mean().alias("score"))
)

windows_assess_long = pair_pre_post(selected_windows, assess_daily,
                                    extra_keys=["workoutid", "workout_name"])
windows_assess_long.write_csv(str(OUT_DIR / "windows_assess_long.csv"))

print(windows_assess_long.group_by("workoutid")
      .agg(pl.col("workout_name").first(), pl.col("uid").n_unique().alias("unique_users"))
      .sort("workoutid"))

# ---- 10.1 RPM: pre/post summary and stepwise models --------------------------
rpm_pd = to_pandas_dates(windows_assess_long.filter(pl.col("workoutid") == RPM_ID))
summarize_pre_post(rpm_pd, "RPM", "rpm_change_distribution.png")

rpm_age = (data[data["uid"].isin(rpm_pd["uid"])][["uid", "year_of_birth"]]
           .drop_duplicates(subset=["uid"])
           .assign(age_group_c=lambda d: d["year_of_birth"] - 5))

rpm_model_df, rpm_models = run_outcome_models(
    rpm_pd, rpm_age, factor_df, baseline_df, engagement_df, label="RPM",
    table_path=str(OUT_DIR / "model_comparison_RPM_table.docx"),
    csv_path=OUT_DIR / "predictors_df_assess.csv")


# =============================================================================
# 11. COMBINED PRE/POST FIGURE (RPM + CFQ)
# =============================================================================
def plot_pre_post(ax, df, ylabel, title, panel_label):
    """Swarm + boxplot + mean-to-mean line with 95% CIs."""
    order = ["Pre", "Post"]
    colors = {"Pre": "#CCEBC5", "Post": "#DECBE4"}
    long = (df[["pre_score", "post_score"]]
            .rename(columns={"pre_score": "Pre", "post_score": "Post"})
            .melt(var_name="timepoint", value_name="score").dropna())

    sns.swarmplot(data=long, x="timepoint", y="score", order=order,
                  color="black", alpha=0.25, size=1.8, zorder=1, ax=ax)
    sns.boxplot(data=long, x="timepoint", y="score", order=order, hue="timepoint",
                hue_order=order, palette=colors, dodge=False, legend=False,
                width=0.4, fliersize=2, zorder=10, boxprops=dict(alpha=0.5), ax=ax)

    g = long.groupby("timepoint")["score"]
    means = g.mean().reindex(order)
    ci95 = g.sem().reindex(order) * stats.t.ppf(0.975, g.count().reindex(order) - 1)
    ax.errorbar([0, 1], means.values, yerr=ci95.values, color="black", marker="o",
                markersize=6, linewidth=2, elinewidth=2, capsize=5, capthick=2, zorder=20)

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.grid(False)
    ax.text(-0.12, 1.06, panel_label, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="bottom")


fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
plot_pre_post(axes[0], rpm_pd, "RPM Score", "Objective Cognitive Functioning (RPM)", "a")
plot_pre_post(axes[1], cfq_pd, "CFQ Score", "Subjective Cognitive Functioning (CFQ)", "b")
fig.tight_layout()
save_fig(fig, "cfq_rpm_pre_post.png")

# =============================================================================
# 12. SELECTION ANALYSIS: INCLUDED VS. EXCLUDED USERS (PPCA SAMPLE)
# =============================================================================
users = data.drop_duplicates("uid").reset_index(drop=True)
played_users = (users[score_cols].notna().T
                .groupby([c.split("_Sess")[0] for c in score_cols]).any().T)

days = selected_windows.select(["uid", "n_distinct_days"]).to_pandas().drop_duplicates("uid")
base = pd.DataFrame({
    "uid": users["uid"],
    "age_category": users["year_of_birth"],
    "n_tasks": played_users.sum(axis=1),
})
for extra in (baseline_df.rename(columns={"mean_s1_difficulty": "baseline_s1"}), days):
    base = base.merge(extra, on="uid", how="left", validate="one_to_one")

SEL_LABELS = {
    "age_category": "Age Category",
    "n_distinct_days": "Training Dose",
    "n_tasks": "Overall Tasks Trained",
    "baseline_s1": "Baseline Training (Session 1)",
}


def compare_selected(ids, label):
    selected = base["uid"].isin(ids)
    rows = []
    for v in SEL_LABELS:
        a = base.loc[selected, v].dropna()
        b = base.loc[~selected, v].dropna()
        pooled_sd = np.sqrt((a.var() + b.var()) / 2)
        rows.append({"variable": v,
                     "n_in": len(a), "M_in": a.mean(), "SD_in": a.std(), "Mdn_in": a.median(),
                     "n_ex": len(b), "M_ex": b.mean(), "SD_ex": b.std(), "Mdn_ex": b.median(),
                     "SMD": (a.mean() - b.mean()) / pooled_sd})
    out = pd.DataFrame(rows)

    group = pd.Series(np.where(selected, "Selected", "Not selected"),
                      index=base.index, name="group")
    age = pd.crosstab(base["age_category"], group, normalize="columns") * 100

    print(f"\n{'=' * 60}\n{label}: included vs. excluded\n{'=' * 60}")
    for r in out.to_dict("records"):
        print(f"\n{label}: {SEL_LABELS[r['variable']]}")
        print(f"  Included: n = {r['n_in']}, M = {r['M_in']:.2f}, "
              f"SD = {r['SD_in']:.2f}, Mdn = {r['Mdn_in']:.2f}")
        print(f"  Excluded: n = {r['n_ex']}, M = {r['M_ex']:.2f}, "
              f"SD = {r['SD_ex']:.2f}, Mdn = {r['Mdn_ex']:.2f}")
        print(f"  SMD = {r['SMD']:.2f}")
    print(f"\n{label}: age category (%)")
    print(age.round(1))

    out.to_csv(OUT_DIR / f"selection_{label}.csv", index=False)
    age.to_csv(OUT_DIR / f"selection_{label}_age.csv")
    return out


def plot_selection_bars(res_cfq, res_rpm):
    plot_vars = list(SEL_LABELS)
    res_cfq = res_cfq.set_index("variable").loc[plot_vars]
    res_rpm = res_rpm.set_index("variable").loc[plot_vars]
    colors = ["#C9B6DB", "#A8D8D3"]
    width = 0.10
    x = np.array([0, 0.35])

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, var in zip(axes.flat, plot_vars):
        a, b = res_cfq.loc[var], res_rpm.loc[var]
        for res, offset, color in [(a, -width / 2, colors[0]), (b, width / 2, colors[1])]:
            means = [res["M_in"], res["M_ex"]]
            ci = [1.96 * res["SD_in"] / np.sqrt(res["n_in"]),
                  1.96 * res["SD_ex"] / np.sqrt(res["n_ex"])]
            ax.bar(x + offset, means, width, yerr=ci, capsize=3, color=color,
                   edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(["Included", "Excluded"])
        ax.set_title(SEL_LABELS[var], fontsize=11, fontweight="bold", pad=27)
        ax.set_ylabel("Mean")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.5, 1.04, f"SMD: CFQ = {a['SMD']:.2f} | RPM = {b['SMD']:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=9)

    fig.tight_layout(rect=[0, 0.07, 1, 0.95], h_pad=3.0)
    fig.legend(handles=[mpatches.Patch(facecolor=colors[0], edgecolor="black", label="CFQ"),
                        mpatches.Patch(facecolor=colors[1], edgecolor="black", label="RPM")],
               loc="lower center", ncol=2, frameon=False)
    save_fig(fig, "supp_barplot_selection_CFQ_RPM.png")


results_cfq = compare_selected(cfq_pd["uid"].unique(), "CFQ")
results_rpm = compare_selected(rpm_pd["uid"].unique(), "RPM")
plot_selection_bars(results_cfq, results_rpm)

print("\nDone.")
