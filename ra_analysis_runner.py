#!/usr/bin/env python3
"""
RA Review Analysis Runner (Python 3.11)
======================================

Parts
-----
Part A) Spearman correlation between:
  • manual “Score: x.y” in .txt headers (from TXT_DIR)
  • model ‘compound’ in cache/ra_sentiment.csv

Part B) Comprehensive analysis on cache/ra_sentiment.csv (+ corpus JSON):
  • Collapse “Group” genders into parent genders (FLINTA / Cisgender Man)
  • Build 4 analysis cells: Cisgender Man→Cisgender Man, Cisgender Man→FLINTA, FLINTA→Cisgender Man, FLINTA→FLINTA
  • Descriptives, effect sizes, t/MWU, ANOVA, Tukey (4 groups), trends, OLS (HC3)
  • Distribution tests, threshold analysis with robust odds ratios (+ 95% CI)
  • Saves tidy tables to disk; optional PNG plots

Part C) Advanced figures, saved to outdir/part_C/figs:
  1) 

Quickstart
----------
$ python ra_analysis_runner.py \
    --txt-dir gold_sampled_regression_texts \
    --csv cache/ra_sentiment.csv \
    --corpus cache/corpus_cache.json \
    --outdir outputs \
    --run A B C \
    --plots

Notes
-----
• Requires: numpy, pandas, scipy, statsmodels, (matplotlib for plots).
• Prints key results and writes CSV/MD tables under --outdir.
• Figures for Part C are written under --outdir/part_C/figs as PNGs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Dict

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.multicomp import pairwise_tukeyhsd

import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)

# Optional plotting (import lazily if requested)
plt = None
pd.options.mode.copy_on_write = True

# Global constants for plotting & thresholds
FAV_THRESHOLD = 0.1137
PALETTE = {"Cisgender Man": "#6390F8", "FLINTA": "#EB63F8"}  # consistent across plots
CELL_ORDER = [
    "Cisgender Man→Cisgender Man",
    "Cisgender Man→FLINTA",
    "FLINTA→Cisgender Man",
    "FLINTA→FLINTA",
]

# ────────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ────────────────────────────────────────────────────────────────────────────────

def norm_id(raw: str) -> str:
    """lower-case, spaces→_, strip leading 'disk', keep a-z0-9_ only"""
    raw = raw.lower()
    raw = re.sub(r"^disk[ _]*", "", raw)
    raw = raw.replace(" ", "_")
    return re.sub(r"[^a-z0-9_]", "", raw)


def describe_series(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {k: np.nan for k in ["mean","sd","median","IQR","skew","kurtosis","min","max","extreme"]}
    return {
        "mean":     float(s.mean()),
        "sd":       float(s.std(ddof=1)),
        "median":   float(s.median()),
        "IQR":      float(s.quantile(0.75) - s.quantile(0.25)),
        "skew":     float(stats.skew(s, bias=False)) if len(s) >= 3 else np.nan,
        "kurtosis": float(stats.kurtosis(s, fisher=True, bias=False)) if len(s) >= 4 else np.nan,
        "min":      float(s.min()),
        "max":      float(s.max()),
        "extreme":  int((s.abs() > 0.8).sum()),
    }


def cohens_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    if vx == 0 and vy == 0:
        return 0.0
    pooled = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled == 0:
        return float("nan")
    return (x.mean() - y.mean()) / pooled


def hedges_g(x: pd.Series, y: pd.Series) -> float:
    """Small-sample corrected effect size."""
    d = cohens_d(x, y)
    nx, ny = len(pd.to_numeric(x, errors="coerce").dropna()), len(pd.to_numeric(y, errors="coerce").dropna())
    df = nx + ny - 2
    if df <= 0 or np.isnan(d):
        return float("nan")
    J = 1 - (3 / (4*df - 1))
    return d * J


def clean_xy(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = pd.to_numeric(x, errors="coerce").dropna().values
    y = pd.to_numeric(y, errors="coerce").dropna().values
    return x, y


def simplify_gender(g: str | None) -> str:
    g = (g or "").strip()
    if g in {"FLINTA", "FLINTA Group"}:
        return "FLINTA"
    if g in {"Cisgender Man", "Male Group"}:
        return "Cisgender Man"
    if g in {"Mixed Group"}:
        return "Mixed"
    if g in {"Unknown", "Unknown Group"}:
        return "Unknown"
    if g.startswith("Organisation"):
        return "Organisation"
    return g or "Unknown"


def ensure_outdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, outdir: Path, name: str) -> None:
    ensure_outdir(outdir)
    csv_path = outdir / f"{name}.csv"
    md_path = outdir / f"{name}.md"
    df.to_csv(csv_path, index=False)
    # lightweight markdown
    with md_path.open("w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))
    logging.info("Saved: %s, %s", csv_path, md_path)


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    z = stats.norm.ppf(1 - alpha/2.0)
    denom = 1 + z**2 / n
    center = (p + z**2/(2*n)) / denom
    half = (z * math.sqrt((p*(1-p) + z**2/(4*n))/n)) / denom
    return (center - half, center + half)


def log_or_ci(a: int, b: int, c: int, d: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """2x2 table:
         favourable   unfavourable
      G1     a            b
      G2     c            d
    Returns (logOR, lo, hi) using normal approx on log scale with Haldane-Anscombe continuity correction.
    """
    a += 0.5; b += 0.5; c += 0.5; d += 0.5
    orr = (a*d) / (b*c)
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    z = stats.norm.ppf(1 - alpha/2.0)
    log_or = math.log(orr)
    return log_or, log_or - z*se, log_or + z*se


def bootstrap_ci(diff_values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    lo = np.quantile(diff_values, alpha/2.0)
    hi = np.quantile(diff_values, 1 - alpha/2.0)
    return float(lo), float(hi)


def ecdf(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.sort(arr)
    y = np.arange(1, len(arr) + 1) / len(arr)
    return arr, y


# ────────────────────────────────────────────────────────────────────────────────
# PART A — Spearman correlation (manual header vs model compound)
# ────────────────────────────────────────────────────────────────────────────────

@dataclass
class SpearmanResult:
    n: int
    rho: float
    p: float
    unmatched_txt: int
    unmatched_csv: int


def run_spearman(txt_dir: Path, csv_path: Path, outdir: Path) -> SpearmanResult:
    if not txt_dir.exists():
        raise FileNotFoundError(f"Missing folder: {txt_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    # 1) load model scores
    model: dict[str, float] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            left = str(row["review_id"]).split(".txt", 1)[0]
            key = norm_id(left)
            try:
                model[key] = float(row["compound"])
            except (ValueError, TypeError):
                continue
    csv_keys = set(model)

    # 2) scan human scores
    human: list[float] = []
    pred: list[float] = []
    seen_txt: set[str] = set()
    score_re = re.compile(r"(?mi)^\s*score:\s*([0-9]+(?:\.[0-9]+)?)")

    for txt in txt_dir.glob("*.txt*"):  # matches “…txt__…”
        left = txt.name.split(".txt", 1)[0]
        key = norm_id(left)
        try:
            with txt.open(encoding="utf-8", errors="ignore") as f:
                head = f.read(4096)
            m = score_re.search(head)
            if not m:
                continue
            h = float(m.group(1))
        except Exception as e:
            logging.warning("TXT parse issue %s: %s", txt.name, e)
            continue

        if key in model:
            human.append(h)
            pred.append(model[key])
            seen_txt.add(key)

    n = len(human)
    if n < 2:
        raise RuntimeError("Still no matches – inspect a txt filename and its CSV review_id "
                           "to refine norm_id().")

    rho, p = stats.spearmanr(human, pred)
    unmatched_txt_keys = sorted(
        {norm_id(p.name.split('.txt', 1)[0]) for p in txt_dir.glob('*.txt*')} - seen_txt
    )
    unmatched_csv_keys = sorted(csv_keys - seen_txt)

    # Save diagnostics
    ensure_outdir(outdir)
    (outdir / "unmatched_txt_keys.txt").write_text("\n".join(unmatched_txt_keys), encoding="utf-8")
    (outdir / "unmatched_csv_keys.txt").write_text("\n".join(unmatched_csv_keys), encoding="utf-8")

    logging.info("Paired reviews: %d | Spearman rho=%.4f (p=%.2e)", n, rho, p)
    return SpearmanResult(n, float(rho), float(p), len(unmatched_txt_keys), len(unmatched_csv_keys))


# ────────────────────────────────────────────────────────────────────────────────
# PART B — Comprehensive analysis
# ────────────────────────────────────────────────────────────────────────────────

@dataclass
class ThresholdInfo:
    threshold: float
    n_strata_used: int
    strata_target: int = 12


def load_core(csv_path: Path, corpus_json: Path) -> pd.DataFrame:
    """Load sentiment CSV + corpus JSON, attach text/author, simplify genders, and build 2×2 group."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    if not corpus_json.exists():
        raise FileNotFoundError(f"Missing JSON: {corpus_json}")

    # Read CSV
    df = pd.read_csv(csv_path, parse_dates=["date"])

    # Alias CSV author field so downstream code finds 'author'
    if "author" not in df.columns and "author_name" in df.columns:
        df = df.rename(columns={"author_name": "author"})

    # Tidy author for grouping/models
    if "author" in df.columns:
        s = df["author"].astype(str).str.strip()
        s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        s = s.str.replace(r"\s+", " ", regex=True)
        df["author"] = s.fillna("Unknown").astype(str)
        # Optional: categorical helps MixedLM grouping be explicit
        df["author"] = df["author"].astype("category")

    # Attach year
    df["year"] = df["date"].dt.year

    # Read corpus JSON and attach text (robust to id formatting)
    with open(corpus_json, encoding="utf-8") as f:
        raw = json.load(f)

    # Build both direct and normalised maps
    text_map_direct = {k: (v or {}).get("processed_content", "") for k, v in raw.items()}
    text_map_norm = {
        norm_id(str(k).split(".txt", 1)[0]): (v or {}).get("processed_content", "")
        for k, v in raw.items()
    }

    # Compute a normalised key for the CSV rows
    df["_norm_key"] = (
        df["review_id"].astype(str).str.split(".txt", n=1, expand=True)[0].map(norm_id)
    )

    # First try direct map on exact review_id; fall back to normalised map
    df["text"] = df["review_id"].map(text_map_direct)
    df.loc[df["text"].isna() | (df["text"] == ""), "text"] = df.loc[
        df["text"].isna() | (df["text"] == ""), "_norm_key"
    ].map(text_map_norm)

    # Simplify gender categories
    df["author_gender_simple"] = df["author_gender"].map(simplify_gender)
    df["artist_gender_simple"] = df["artist_gender"].map(simplify_gender)

    # Build the 2×2 group label (only for Cis vs FLINTA pairs)
    df["group"] = pd.Series(index=df.index, dtype="object")
    df.loc[
        (df.author_gender_simple == "Cisgender Man") & (df.artist_gender_simple == "Cisgender Man"),
        "group",
    ] = "Cisgender Man→Cisgender Man"
    df.loc[
        (df.author_gender_simple == "Cisgender Man") & (df.artist_gender_simple == "FLINTA"),
        "group",
    ] = "Cisgender Man→FLINTA"
    df.loc[
        (df.author_gender_simple == "FLINTA") & (df.artist_gender_simple == "Cisgender Man"),
        "group",
    ] = "FLINTA→Cisgender Man"
    df.loc[
        (df.author_gender_simple == "FLINTA") & (df.artist_gender_simple == "FLINTA"),
        "group",
    ] = "FLINTA→FLINTA"

    # Clean up helper column
    df.drop(columns=["_norm_key"], errors="ignore", inplace=True)

    return df


def filter_valid_groups(df: pd.DataFrame) -> pd.DataFrame:
    valid_groups = {"Cisgender Man→Cisgender Man", "Cisgender Man→FLINTA", "FLINTA→Cisgender Man", "FLINTA→FLINTA"}
    return df[df["group"].isin(valid_groups)].copy()


def descriptive_tables(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    metrics = ["compound", "pos", "neg"]
    rows = []
    for grp, sub in df.groupby("group", sort=False):
        n = len(sub)
        for m in metrics:
            st = describe_series(sub[m])
            rows.append({"group": grp, "metric": m, "N": n, **st})
    res = pd.DataFrame(rows)
    save_table(res, outdir, "descriptives_by_group")
    return res


def effect_and_tests(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    metrics = ["compound", "pos", "neg"]
    pairs = [
        ("Cisgender Man→Cisgender Man", "Cisgender Man→FLINTA"),
        ("FLINTA→Cisgender Man", "FLINTA→FLINTA"),
        ("Cisgender Man→Cisgender Man", "FLINTA→Cisgender Man"),
        ("Cisgender Man→FLINTA", "FLINTA→FLINTA"),
    ]
    rows = []
    for g1, g2 in pairs:
        s1, s2 = df[df.group == g1], df[df.group == g2]
        for m in metrics:
            x, y = clean_xy(s1[m], s2[m])
            if len(x) < 2 or len(y) < 2:
                rows.append({"g1": g1, "g2": g2, "metric": m})
                continue
            t, p_t = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
            u, p_u = stats.mannwhitneyu(x, y, alternative="two-sided", method="auto")
            d = cohens_d(pd.Series(x), pd.Series(y))
            g = hedges_g(pd.Series(x), pd.Series(y))
            rows.append({
                "g1": g1, "g2": g2, "metric": m,
                "t": float(t), "p_t": float(p_t),
                "U": float(u), "p_u": float(p_u),
                "cohens_d": float(d), "hedges_g": float(g),
                "n1": int(len(x)), "n2": int(len(y)),
            })
    res = pd.DataFrame(rows)
    # Benjamini–Hochberg FDR within each metric/test
    for col in ["p_t", "p_u"]:
        res[f"{col}_bh"] = np.nan
        for m in res["metric"].dropna().unique():
            mask = (res["metric"] == m) & res[col].notna()
            pvals = res.loc[mask, col].values
            if pvals.size:
                order = np.argsort(pvals)
                ranked = np.empty_like(order, dtype=float)
                ranked[order] = np.minimum.accumulate((pvals[order][::-1] * pvals.size / (np.arange(pvals.size, 0, -1))))[::-1]
                res.loc[mask, f"{col}_bh"] = ranked
    save_table(res, outdir, "pairwise_tests_effect_sizes")
    return res


def anova_and_tukey(df: pd.DataFrame, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Two-way ANOVA on compound
    mod = smf.ols("compound ~ C(author_gender_simple)*C(artist_gender_simple)", data=df).fit()
    anova_res = sm.stats.anova_lm(mod, typ=2)
    anova_df = anova_res.reset_index().rename(columns={"index": "term"})
    save_table(anova_df, outdir, "anova_2x2_compound")

    # Tukey (4 groups)
    df["combo_simple"] = df["author_gender_simple"] + "→" + df["artist_gender_simple"]
    tk = pairwise_tukeyhsd(df["compound"], df["combo_simple"])

    # Statsmodels stores pair indices as a tuple of arrays (i1, i2).
    pair_idx = getattr(getattr(tk, "_multicomp", tk), "pairindices", None)
    if pair_idx is None:
        # Fallback: parse summary()
        summ = tk.summary()
        data = []
        headers = [str(h) for h in summ.data[0]]
        for row in summ.data[1:]:
            data.append([str(x) for x in row])
        sdf = pd.DataFrame(data, columns=headers)
        sdf = sdf.rename(columns={"p-adj":"p_value","meandiff":"mean_diff","reject":"reject"})
        for c in ["mean_diff","p_value"]:
            sdf[c] = pd.to_numeric(sdf[c], errors="coerce")
        sdf["reject"] = sdf["reject"].astype(str).str.strip().str.lower().isin(["true","1","yes"])
        tukey_df = sdf[["group1","group2","mean_diff","p_value","reject"]].copy()
    else:
        i1, i2 = pair_idx  # shape: (n_pairs,)
        tukey_df = pd.DataFrame(
            np.column_stack([i1, i2, tk.meandiffs, tk.pvalues, tk.reject]),
            columns=["i1", "i2", "mean_diff", "p_value", "reject"]
        )
        labs = list(tk.groupsunique)
        tukey_df["group1"] = tukey_df["i1"].astype(int).map(lambda i: labs[i])
        tukey_df["group2"] = tukey_df["i2"].astype(int).map(lambda i: labs[i])
        tukey_df = tukey_df.drop(columns=["i1","i2"])[["group1","group2","mean_diff","p_value","reject"]]

    save_table(tukey_df, outdir, "tukey_hsd_compound")
    return anova_df, tukey_df


def temporal_trends(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    rows = []
    for grp, sub in df.groupby("group"):
        yearly = sub.groupby("year", as_index=False)["compound"].mean()
        if len(yearly) < 2:
            continue
        rho, p_rho = stats.spearmanr(yearly["year"], yearly["compound"])
        slope, intercept, r, p_lr, stderr = stats.linregress(yearly["year"], yearly["compound"])
        rows.append({
            "group": grp, "n_years": int(len(yearly)),
            "rho": float(rho), "p_rho": float(p_rho),
            "slope": float(slope), "p_lr": float(p_lr),
        })
    res = pd.DataFrame(rows)
    save_table(res, outdir, "temporal_trends")
    return res


def regressions(df: pd.DataFrame, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "eval_sents" not in df.columns:
        df["eval_sents"] = 0
    # Simple
    m1 = smf.ols("compound ~ C(author_gender_simple)+C(artist_gender_simple)", data=df).fit(cov_type="HC3")
    summ1 = m1.summary2().tables[1].reset_index().rename(columns={"index": "term"})
    save_table(summ1, outdir, "ols_simple_HC3")
    # Interaction + controls
    m2 = smf.ols("compound ~ C(author_gender_simple)*C(artist_gender_simple) + year + eval_sents", data=df).fit(cov_type="HC3")
    summ2 = m2.summary2().tables[1].reset_index().rename(columns={"index": "term"})
    save_table(summ2, outdir, "ols_interact_controls_HC3")
    return summ1, summ2


def distribution_tests(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    pairs = [
        ("Cisgender Man→Cisgender Man", "Cisgender Man→FLINTA"),
        ("FLINTA→Cisgender Man", "FLINTA→FLINTA"),
        ("Cisgender Man→Cisgender Man", "FLINTA→Cisgender Man"),
        ("Cisgender Man→FLINTA", "FLINTA→FLINTA"),
    ]
    rows = []
    for g1, g2 in pairs:
        x, y = clean_xy(df[df.group == g1]["compound"], df[df.group == g2]["compound"])
        if len(x) < 2 or len(y) < 2:
            rows.append({"g1": g1, "g2": g2})
            continue
        ks, p_ks = stats.ks_2samp(x, y, alternative="two-sided", method="auto")
        l, p_lev = stats.levene(x, y, center="median")
        rows.append({"g1": g1, "g2": g2, "ks": float(ks), "p_ks": float(p_ks), "levene": float(l), "p_levene": float(p_lev)})
    res = pd.DataFrame(rows)
    save_table(res, outdir, "distribution_tests")
    return res


def compute_threshold_and_or(df: pd.DataFrame, txt_dir: Path, outdir: Path) -> tuple[ThresholdInfo, pd.DataFrame, pd.DataFrame]:
    score_re = re.compile(r"(?mi)^\s*score:\s*([0-9]+(?:\.[0-9]+)?)")
    human_scores: dict[str, float] = {}
    threshold = 0.15  # fallback

    # 1) Parse human scores from TXT headers (same key normalisation as elsewhere)
    if txt_dir.exists():
        for txt in txt_dir.glob("*.txt*"):
            try:
                left = txt.name.split(".txt", 1)[0]
                key = norm_id(left)
                with txt.open(encoding="utf-8", errors="ignore") as f:
                    head = f.read(4096)
                m = score_re.search(head)
                if m:
                    human_scores[key] = float(m.group(1))
            except Exception:
                continue

    # 2) Join human scores to df
    df = df.copy()
    df["_norm_key"] = df["review_id"].astype(str).str.split(".txt", n=1, expand=True)[0].map(norm_id)
    df["human_score"] = df["_norm_key"].map(human_scores)

    # 3) Build time periods (early/mid/recent) from year terciles
    period_labels = ["early", "mid", "recent"]
    try:
        df["period"] = pd.qcut(df["year"], q=3, labels=period_labels, duplicates="drop")
    except Exception:
        df["period"] = pd.cut(df["year"], bins=3, labels=period_labels, include_lowest=True)

    # 4) Compute per-stratum medians and combine with equal weights across strata
    valid_groups = ["Cisgender Man→Cisgender Man", "Cisgender Man→FLINTA", "FLINTA→Cisgender Man", "FLINTA→FLINTA"]
    strata_medians: list[float] = []

    for g in valid_groups:
        for p in period_labels:
            sub = df[(df["group"] == g) & (df["period"] == p) & df["human_score"].notna()]
            if len(sub) < 2:
                continue
            hs_med = sub["human_score"].median()
            comp_top = pd.to_numeric(
                sub.loc[sub["human_score"] >= hs_med, "compound"],
                errors="coerce"
            ).dropna()
            if len(comp_top) == 0:
                continue
            strata_medians.append(float(comp_top.median()))

    if len(strata_medians) >= 1:
        threshold = float(np.median(strata_medians))
    else:
        hs_all = pd.to_numeric(df["human_score"], errors="coerce").dropna()
        if len(hs_all) >= 2:
            global_top = df.loc[df["human_score"] >= hs_all.median(), "compound"]
            threshold = float(pd.to_numeric(global_top, errors="coerce").median())
        else:
            threshold = 0.12
            logging.warning("No aligned human scores; using fallback threshold=0.12.")

    info = ThresholdInfo(threshold=float(threshold), n_strata_used=len(strata_medians))

    # 5) Mark favourable and compute group proportions
    df["favourable"] = pd.to_numeric(df["compound"], errors="coerce") > threshold
    prop_rows = []
    for grp, sub in df.groupby("group"):
        prop = sub["favourable"].mean()
        prop_rows.append({"group": grp, "favourable_prop": float(prop), "favourable_n": int(sub['favourable'].sum()), "N": int(len(sub))})
    props_df = pd.DataFrame(prop_rows).sort_values("group")
    save_table(props_df, outdir, "favourable_props")

    # 6) Odds ratios with Haldane–Anscombe correction and 95% CI
    pairs = [
        ("Cisgender Man→Cisgender Man", "Cisgender Man→FLINTA"),
        ("FLINTA→Cisgender Man", "FLINTA→FLINTA"),
        ("Cisgender Man→Cisgender Man", "FLINTA→Cisgender Man"),
        ("Cisgender Man→FLINTA", "FLINTA→FLINTA"),
    ]
    or_rows = []
    for g1, g2 in pairs:
        sub = df[df["group"].isin([g1, g2])]
        tab = pd.crosstab(sub["group"], sub["favourable"]).reindex(
            index=[g1, g2], columns=[False, True], fill_value=0
        )
        ct = Table2x2((tab + 0.5).values)
        orr = float(ct.oddsratio)
        lo, hi = ct.oddsratio_confint()
        or_rows.append({"g1": g1, "g2": g2, "odds_ratio": orr, "ci_low": float(lo), "ci_high": float(hi)})
    or_df = pd.DataFrame(or_rows)
    save_table(or_df, outdir, "odds_ratios")

    # Save threshold info
    th_df = pd.DataFrame([{"threshold": info.threshold, "n_strata_used": info.n_strata_used, "strata_target": info.strata_target}])
    save_table(th_df, outdir, "threshold_info")

    return info, props_df, or_df


def maybe_plots(df: pd.DataFrame, outdir: Path, make_plots: bool) -> None:
    if not make_plots:
        return
    global plt
    if plt is None:
        try:
            import matplotlib.pyplot as plt  # noqa: F401
        except Exception as e:
            logging.warning("Matplotlib not available; skipping plots (%s)", e)
            return

    ensure_outdir(outdir / "plots")
    # 1) Histograms per group (compound)
    for grp, sub in df.groupby("group"):
        fig = plt.figure()
        plt.hist(pd.to_numeric(sub["compound"], errors="coerce").dropna(), bins=30)
        plt.title(f"Compound distribution — {grp}")
        plt.xlabel("compound")
        plt.ylabel("count")
        fig.savefig(outdir / "plots" / f"hist_compound_{grp.replace('→','-')}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    # 2) Yearly mean lineplot (by group)
    for grp, sub in df.groupby("group"):
        yearly = sub.groupby("year", as_index=False)["compound"].mean()
        if len(yearly) < 2:
            continue
        fig = plt.figure()
        plt.plot(yearly["year"], yearly["compound"], marker="o")
        plt.title(f"Yearly mean compound — {grp}")
        plt.xlabel("year")
        plt.ylabel("mean(compound)")
        fig.savefig(outdir / "plots" / f"yearly_mean_{grp.replace('→','-')}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────────
# PART C — Advanced Figures (20)
# ────────────────────────────────────────────────────────────────────────────────

def _ensure_matplotlib():
    global plt
    if plt is None:
        import matplotlib.pyplot as _plt  # noqa: F401
        globals()["plt"] = _plt


def _fig(outdir: Path, name: str, dpi: int = 160):
    ensure_outdir(outdir)
    fig = plt.figure(figsize=(10, 6))
    def save():
        fig.savefig(outdir / f"{name}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig, save


def _twiny_bars(ax, x, n_values, color="#BBBBBB", alpha=0.3):
    ax2 = ax.twinx()
    ax2.bar(x, n_values, width=0.8, alpha=alpha, color=color)
    ax2.set_ylabel("N (bars)")
    ax2.grid(False)
    return ax2


def _rolling_ci(df_stats: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    # expects columns: year, group, mean, sd, n
    out = []
    for g, sub in df_stats.groupby("group"):
        sub = sub.sort_values("year")
        # reindex to full year range
        years = np.arange(int(sub["year"].min()), int(sub["year"].max())+1)
        sub = sub.set_index("year").reindex(years).reset_index().rename(columns={"index":"year"})
        # forward fill n/sd=NaN safe
        for c in ["mean","sd","n"]:
            pass  # keep NaNs; rolling will ignore windows with NaN unless min_periods set
        sub["se"] = sub["sd"] / np.sqrt(sub["n"])
        sub["ci_lo"] = sub["mean"] - 1.96 * sub["se"]
        sub["ci_hi"] = sub["mean"] + 1.96 * sub["se"]
        sub["mean_roll"] = sub["mean"].rolling(window=window, center=True, min_periods=2).mean()
        sub["ci_lo_roll"] = sub["ci_lo"].rolling(window=window, center=True, min_periods=2).mean()
        sub["ci_hi_roll"] = sub["ci_hi"].rolling(window=window, center=True, min_periods=2).mean()
        sub["n_roll"] = sub["n"].rolling(window=window, center=True, min_periods=1).mean()
        sub["group"] = g
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def _group_year_stats(df: pd.DataFrame, by: str) -> pd.DataFrame:
    # by: "author" or "artist"
    col = "author_gender_simple" if by == "author" else "artist_gender_simple"
    g = df.groupby([col, "year"]).agg(mean=("compound","mean"), sd=("compound","std"), n=("compound","size")).reset_index()
    g = g.rename(columns={col: "group"})
    return g


def _greyout_mask(ax, years, n_values, threshold=20):
    # Grey vertical spans for insufficient N
    for y, n in zip(years, n_values):
        if pd.isna(n) or n < threshold:
            ax.axvspan(y-0.5, y+0.5, color="#EEEEEE", zorder=0)


def _recent_filter(df: pd.DataFrame) -> pd.DataFrame:
    max_year = int(df["year"].max())
    return df[df["year"] >= (max_year - 4)].copy()


def run_part_c(args) -> None:
    _ensure_matplotlib()
    # Prepare data
    df = load_core(args.csv, args.corpus)
    df = filter_valid_groups(df)
    if "eval_sents" not in df.columns:
        df["eval_sents"] = 0

    # Center continuous covariates for interpretability & stability
    df["eval_sents"] = pd.to_numeric(df["eval_sents"], errors="coerce").fillna(0)
    year_mean = float(df["year"].mean())
    eval_mean = float(df["eval_sents"].mean())
    df["year_c"] = df["year"] - year_mean
    df["eval_sents_c"] = df["eval_sents"] - eval_mean

    out = args.outdir / "part_C"
    figs = out / "figs"
    ensure_outdir(figs)

    # Common axis limits for comparability
    y_min = float(pd.to_numeric(df["compound"], errors="coerce").min())
    y_max = float(pd.to_numeric(df["compound"], errors="coerce").max())
    y_pad = 0.05 * (y_max - y_min if y_max > y_min else 1)
    ylims = (y_min - y_pad, y_max + y_pad)

    # 1) Rolling Mean Sentiment by Year (Author Gender)
    stats_a = _group_year_stats(df, by="author")
    stats_a_roll = _rolling_ci(stats_a, window=3)
    for_plot = stats_a_roll[stats_a_roll["group"].isin(["Cisgender Man", "FLINTA"])]
    fig, save = _fig(figs, "01_rolling_mean_author", dpi=args.fig_dpi)
    ax = plt.gca()
    for g in ["Cisgender Man", "FLINTA"]:
        sub = for_plot[for_plot["group"] == g]
        ax.plot(sub["year"], sub["mean_roll"], label=g, linewidth=2, color=PALETTE.get(g, None))
        ax.fill_between(sub["year"], sub["ci_lo_roll"], sub["ci_hi_roll"], alpha=0.2, color=PALETTE.get(g, None))
    # N bars
    ns = stats_a.groupby("year")["n"].sum().reindex(sorted(stats_a["year"].unique()), fill_value=np.nan)
    _twiny_bars(ax, ns.index.values, ns.values)
    _greyout_mask(ax, ns.index.values, ns.values, threshold=20)
    ax.set_title("Centered 3-year Rolling Mean (Author Gender)")
    ax.set_xlabel("Year"); ax.set_ylabel("Compound sentiment score"); ax.set_ylim(ylims); ax.legend()
    save()

    # 2) Rolling Mean Sentiment by Year (Artist Gender)
    stats_r = _group_year_stats(df, by="artist")
    stats_r_roll = _rolling_ci(stats_r, window=3)
    for_plot = stats_r_roll[stats_r_roll["group"].isin(["Cisgender Man", "FLINTA"])]
    fig, save = _fig(figs, "02_rolling_mean_artist", dpi=args.fig_dpi)
    ax = plt.gca()
    for g in ["Cisgender Man", "FLINTA"]:
        sub = for_plot[for_plot["group"] == g]
        ax.plot(sub["year"], sub["mean_roll"], label=g, linewidth=2, color=PALETTE.get(g, None))
        ax.fill_between(sub["year"], sub["ci_lo_roll"], sub["ci_hi_roll"], alpha=0.2, color=PALETTE.get(g, None))
    ns = stats_r.groupby("year")["n"].sum().reindex(sorted(stats_r["year"].unique()), fill_value=np.nan)
    _twiny_bars(ax, ns.index.values, ns.values)
    _greyout_mask(ax, ns.index.values, ns.values, threshold=20)
    ax.set_title("Centered 3-year Rolling Mean (Artist Gender)")
    ax.set_xlabel("Year"); ax.set_ylabel("Compound sentiment score"); ax.set_ylim(ylims); ax.legend()
    save()

    # 3) Recent-Years Distribution (Author Gender)
    recent = _recent_filter(df)
    fig, save = _fig(figs, "03_recent_distribution_author", dpi=args.fig_dpi)
    ax = plt.gca()
    data_groups = []
    labels = []
    for g in ["Cisgender Man", "FLINTA"]:
        vals = pd.to_numeric(recent.loc[recent["author_gender_simple"] == g, "compound"], errors="coerce").dropna().values
        if vals.size == 0:
            continue
        data_groups.append(vals)
        labels.append(g)
    ax.violinplot(data_groups, showmeans=False, showmedians=False, showextrema=False)
    for i, b in enumerate(data_groups, start=1):
        ax.boxplot([b], positions=[i], widths=0.2, showfliers=False)
        m = float(np.mean(b)); se = float(np.std(b, ddof=1)/np.sqrt(len(b)))
        ax.errorbar([i], [m], yerr=[1.96*se], fmt='o', capsize=3, color=PALETTE.get(labels[i-1], None))
    ax.set_xticks(range(1, len(labels)+1), labels)
    if len(data_groups) == 2:
        x, y = data_groups
        t, p_t = stats.ttest_ind(x, y, equal_var=False)
        u, p_u = stats.mannwhitneyu(x, y, alternative="two-sided")
        d = cohens_d(pd.Series(x), pd.Series(y))
        ax.set_title(f"Recent (last 5 years) — Author: Welch-t p={p_t:.3f}, MWU p={p_u:.3f}, d={d:.2f}")
    ax.set_ylabel("Compound sentiment score"); ax.set_ylim(ylims)
    save()

    # 4) Recent-Years Distribution (Artist Gender)
    fig, save = _fig(figs, "04_recent_distribution_artist", dpi=args.fig_dpi)
    ax = plt.gca()
    data_groups = []
    labels = []
    for g in ["Cisgender Man", "FLINTA"]:
        vals = pd.to_numeric(recent.loc[recent["artist_gender_simple"] == g, "compound"], errors="coerce").dropna().values
        if vals.size == 0:
            continue
        data_groups.append(vals)
        labels.append(g)
    ax.violinplot(data_groups, showmeans=False, showmedians=False, showextrema=False)
    for i, b in enumerate(data_groups, start=1):
        ax.boxplot([b], positions=[i], widths=0.2, showfliers=False)
        m = float(np.mean(b)); se = float(np.std(b, ddof=1)/np.sqrt(len(b)))
        ax.errorbar([i], [m], yerr=[1.96*se], fmt='o', capsize=3, color=PALETTE.get(labels[i-1], None))
    ax.set_xticks(range(1, len(labels)+1), labels)
    if len(data_groups) == 2:
        x, y = data_groups
        t, p_t = stats.ttest_ind(x, y, equal_var=False)
        u, p_u = stats.mannwhitneyu(x, y, alternative="two-sided")
        d = cohens_d(pd.Series(x), pd.Series(y))
        ax.set_title(f"Recent (last 5 years) — Artist: Welch-t p={p_t:.3f}, MWU p={p_u:.3f}, d={d:.2f}")
    ax.set_ylabel("Compound sentiment score"); ax.set_ylim(ylims)
    save()

    # 5) Difference-in-Means Over Time (FLINTA − Cisgender Man) with bootstrap CI
    rng = np.random.default_rng(42)
    def gap_boot(df_in: pd.DataFrame, col: str, n_boot: int = 2000) -> pd.DataFrame:
        rows = []
        for yr, sub in df_in.groupby("year"):
            a = pd.to_numeric(sub.loc[sub[col]=="FLINTA","compound"], errors="coerce").dropna().values
            c = pd.to_numeric(sub.loc[sub[col]=="Cisgender Man","compound"], errors="coerce").dropna().values
            if len(a) >= 3 and len(c) >= 3:
                diff = a.mean() - c.mean()
                diffs = []
                for _ in range(n_boot):
                    aa = rng.choice(a, size=len(a), replace=True)
                    cc = rng.choice(c, size=len(c), replace=True)
                    diffs.append(aa.mean() - cc.mean())
                lo, hi = bootstrap_ci(np.array(diffs))
                rows.append({"year": yr, "diff": diff, "lo": lo, "hi": hi})
        return pd.DataFrame(rows).sort_values("year")

    fig, save = _fig(figs, "05_gap_over_time", dpi=args.fig_dpi)
    ax = plt.gca()
    for col, label, color in [("author_gender_simple","Author gap (FLINTA−Cisgender Man)", PALETTE["FLINTA"]),
                              ("artist_gender_simple","Artist gap (FLINTA−Cisgender Man)", "#54A24B")]:
        g = gap_boot(df, col)
        if g.empty:
            continue
        ax.plot(g["year"], g["diff"], label=label, linewidth=2, color=color)
        ax.fill_between(g["year"], g["lo"], g["hi"], alpha=0.2, color=color)
        mask = (g["lo"] > 0) | (g["hi"] < 0)
        ax.scatter(g.loc[mask, "year"], g.loc[mask, "diff"], s=20)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title("Difference in Means Over Time (FLINTA − Cisgender Man)")
    ax.set_xlabel("Year"); ax.set_ylabel("Δ mean compound"); ax.legend()
    save()

    # 6) Favourable Share Over Time + Odds Ratios
    df["favourable"] = pd.to_numeric(df["compound"], errors="coerce") >= FAV_THRESHOLD
    def shares(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
        rows = []
        for (yr, g), sub in df_in.groupby(["year", col]):
            n = len(sub); s = int(sub["favourable"].sum())
            p = s / n if n else np.nan
            lo, hi = wilson_ci(s, n) if n else (np.nan, np.nan)
            rows.append({"year": yr, "group": g, "p": p, "lo": lo, "hi": hi, "n": n, "s": s})
        return pd.DataFrame(rows)
    auth = shares(df, "author_gender_simple"); art = shares(df, "artist_gender_simple")

    def or_series(sh: pd.DataFrame, base="Cisgender Man", alt="FLINTA") -> pd.DataFrame:
        rows = []
        for yr, sub in sh.groupby("year"):
            row = {"year": yr}
            sb = sub[sub["group"] == base]
            sa = sub[sub["group"] == alt]
            if len(sb)==1 and len(sa)==1:
                a = int(sa["s"]); b = int(sa["n"] - sa["s"])
                c = int(sb["s"]); d = int(sb["n"] - sb["s"])
                log_or, lo, hi = log_or_ci(a, b, c, d)
                row.update({"log_or": log_or, "lo": lo, "hi": hi})
                rows.append(row)
        return pd.DataFrame(rows).sort_values("year")

    fig = plt.figure(figsize=(10,9))
    ax1 = plt.subplot(2,1,1)
    for g in ["Cisgender Man","FLINTA"]:
        sub = auth[auth["group"]==g].sort_values("year")
        ax1.plot(sub["year"], sub["p"], label=f"Author {g}", linewidth=2, color=PALETTE.get(g, None))
        ax1.fill_between(sub["year"], sub["lo"], sub["hi"], alpha=0.2, color=PALETTE.get(g, None))
    for g in ["Cisgender Man","FLINTA"]:
        sub = art[art["group"]==g].sort_values("year")
        ax1.plot(sub["year"], sub["p"], linestyle="--", label=f"Artist {g}")
    ax1.set_title(f"Favourable Share Over Time (threshold={FAV_THRESHOLD:.4f})")
    ax1.set_ylabel("Share favourable"); ax1.legend(ncols=2)

    ax2 = plt.subplot(2,1,2, sharex=ax1)
    ao = or_series(auth); ro = or_series(art)
    if not ao.empty:
        ax2.plot(ao["year"], ao["log_or"], label="Author log(OR FLINTA/Cisgender Man)")
        ax2.fill_between(ao["year"], ao["lo"], ao["hi"], alpha=0.2)
    if not ro.empty:
        ax2.plot(ro["year"], ro["log_or"], label="Artist log(OR FLINTA/Cisgender Man)")
        ax2.fill_between(ro["year"], ro["lo"], ro["hi"], alpha=0.2)
    ax2.axhline(0, linestyle="--")
    ax2.set_ylabel("log(OR)"); ax2.set_xlabel("Year"); ax2.legend()
    plt.tight_layout()
    plt.savefig(figs / "06_favourable_share_and_logOR.png", dpi=args.fig_dpi, bbox_inches="tight")
    plt.close()

    # 7) 2×2 Facet Trend (Author×Artist Cells) with rolling mean + CI
    stats_cells = df.groupby(["group","year"]).agg(mean=("compound","mean"), sd=("compound","std"), n=("compound","size")).reset_index()
    stats_cells_roll = _rolling_ci(stats_cells, window=3)
    fig, save = _fig(figs, "07_facet_trend_cells", dpi=args.fig_dpi)
    for i, cell in enumerate(CELL_ORDER, start=1):
        ax = plt.subplot(2,2,i)
        sub = stats_cells_roll[stats_cells_roll["group"]==cell]
        ax.plot(sub["year"], sub["mean_roll"], linewidth=2)
        ax.fill_between(sub["year"], sub["ci_lo_roll"], sub["ci_hi_roll"], alpha=0.2)
        ax.set_title(cell); ax.set_ylim(ylims)
    plt.tight_layout(); save()

    # 8) Per-Year Heatmap (2×2 Cells)
    pivot_mean = df.pivot_table(index="year", columns="group", values="compound", aggfunc="mean").reindex(columns=CELL_ORDER)
    pivot_n = df.pivot_table(index="year", columns="group", values="compound", aggfunc="size").reindex(columns=CELL_ORDER)
    fig, save = _fig(figs, "08_heatmap_cells", dpi=args.fig_dpi)
    ax = plt.gca()
    im = ax.imshow(pivot_mean.values, aspect="auto", origin="lower")
    ax.set_xticks(range(len(CELL_ORDER)), CELL_ORDER, rotation=45, ha="right")
    years = list(pivot_mean.index)
    ax.set_yticks(range(len(years)), years)
    for i in range(pivot_mean.shape[0]):
        for j in range(pivot_mean.shape[1]):
            n = pivot_n.values[i,j] if not np.isnan(pivot_n.values[i,j]) else 0
            ax.text(j, i, f"{n:.0f}", ha="center", va="center", fontsize=7, color="white")
    ax.set_title("Yearly Mean Compound (numbers show N)")
    plt.colorbar(im, ax=ax, label="mean compound")
    save()

    # 9) Ridge (Joy) Densities for author & artist
    from scipy.stats import gaussian_kde
    def ridge(df_in: pd.DataFrame, by: str, name: str):
        fig = plt.figure(figsize=(10,6))
        ax = plt.gca()
        groups = ["Cisgender Man","FLINTA"]
        offsets = np.arange(len(groups)) * 1.0
        xs = np.linspace(df_in["compound"].min(), df_in["compound"].max(), 200)
        for idx, g in enumerate(groups):
            vals = pd.to_numeric(df_in.loc[df_in[by]==g, "compound"], errors="coerce").dropna().values
            if len(vals) < 5:
                continue
            kde = gaussian_kde(vals)
            ys = kde(xs)
            ys = ys / ys.max() * 0.8
            ax.fill_between(xs, offsets[idx], offsets[idx] + ys, alpha=0.5)
            ax.plot(xs, offsets[idx] + ys)
            ax.text(xs[0], offsets[idx]+0.85, f"{by.split('_')[0].title()} {g}", va="bottom", fontsize=9)
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.axvline(FAV_THRESHOLD, linestyle="--", linewidth=1)
        ax.set_yticks([]); ax.set_xlabel("compound"); ax.set_title("Ridge Densities")
        plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    ridge(df, "author_gender_simple", "09_ridge_author.png")
    ridge(df, "artist_gender_simple", "09_ridge_artist.png")

    # 10) ECDF + ECDF Difference (author & artist)
    def ecdf_plot(by: str, name: str):
        fig = plt.figure(figsize=(10,8))
        ax1 = plt.subplot(2,1,1)
        groups = []
        xgrid = None
        curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for g in ["Cisgender Man","FLINTA"]:
            vals = pd.to_numeric(df.loc[df[by]==g, "compound"], errors="coerce").dropna().values
            if len(vals) < 2:
                continue
            x, y = ecdf(vals)
            ax1.plot(x, y, label=g)
            groups.append(g)
            curves[g] = (x, y)
            xgrid = x if xgrid is None else np.unique(np.concatenate([xgrid, x]))
        ax1.legend(); ax1.set_title(f"ECDF — {by.split('_')[0].title()}"); ax1.set_ylabel("ECDF")
        ax1.axvline(FAV_THRESHOLD, linestyle="--"); ax1.axvline(0, linestyle="--")
        ax2 = plt.subplot(2,1,2, sharex=ax1)
        if len(curves)==2 and xgrid is not None:
            from numpy import interp
            y1 = np.interp(xgrid, curves[groups[0]][0], curves[groups[0]][1])
            y2 = np.interp(xgrid, curves[groups[1]][0], curves[groups[1]][1])
            diff = y2 - y1
            ax2.plot(xgrid, diff)
            ks, p_ks = stats.ks_2samp(
                pd.to_numeric(df.loc[df[by]==groups[0],"compound"], errors="coerce").dropna().values,
                pd.to_numeric(df.loc[df[by]==groups[1],"compound"], errors="coerce").dropna().values,
            )
            ax2.set_title(f"ECDF Difference (KS p={p_ks:.3g})")
        ax2.set_xlabel("compound"); ax2.set_ylabel("Δ ECDF (FLINTA − Cisgender Man)")
        plt.tight_layout(); plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    ecdf_plot("author_gender_simple", "10_ecdf_author.png")
    ecdf_plot("artist_gender_simple", "10_ecdf_artist.png")

    # 11) Within-Author Paired Differences (FLINTA − Cisgender Man) same year ±1
    if "author" in df.columns:
        dfa = df.copy()
        dfa["yr_bucket"] = dfa["year"]
        m = dfa.groupby(["author","yr_bucket","artist_gender_simple"]).agg(m=("compound","mean")).reset_index()
        rows = []
        for auth, sub in m.groupby("author"):
            piv = sub.pivot_table(index="yr_bucket", columns="artist_gender_simple", values="m")
            if "FLINTA" not in piv.columns or "Cisgender Man" not in piv.columns:
                continue
            for y in piv.index:
                fl = piv.loc[piv.index.intersection([y-1,y,y+1]), "FLINTA"].dropna()
                ci = piv.loc[piv.index.intersection([y-1,y,y+1]), "Cisgender Man"].dropna()
                if len(fl) and len(ci):
                    rows.append({"author": auth, "y": y, "delta": float(fl.mean() - ci.mean())})
        paired = pd.DataFrame(rows)
        by_author = paired.groupby("author")["delta"].mean().reset_index()
        fig, save = _fig(figs, "11_within_author_paired", dpi=args.fig_dpi)
        ax = plt.gca()
        if not by_author.empty:
            sa = by_author.sort_values("delta")
            ax.plot(sa["delta"], np.arange(len(sa)), marker="o", linestyle="none")
            ax.axvline(0, linestyle="--")
            mu = sa["delta"].mean(); se = sa["delta"].std(ddof=1)/np.sqrt(len(sa))
            ax.errorbar([mu], [len(sa)+1], xerr=[1.96*se], fmt='o', capsize=3)
            w, p_w = stats.wilcoxon(sa["delta"])
            ax.set_title(f"Within-Author Δ (FLINTA−Cisgender Man), Wilcoxon p={p_w:.3g}")
            ax.set_xlabel("Author-level Δ"); ax.set_yticks([])
        save()
    else:
        (out / "11_missing_author_column.txt").write_text("Skipped within-author plot: 'author' column not found.", encoding="utf-8")

    # 12) Mixed-Effects Caterpillar (Author Random Intercepts)
    if "author" in df.columns:
        try:
            md = smf.mixedlm(
                "compound ~ C(author_gender_simple)+C(artist_gender_simple)+year_c+eval_sents_c",
                data=df, groups=df["author"]
            )
            mfit = md.fit(method="lbfgs")
            re = mfit.random_effects  # dict: author -> intercept-like structure

            # Robust BLUP extraction
            def _blup_intercept(v):
                import pandas as _pd, numpy as _np
                if isinstance(v, dict):
                    return float(v.get("Intercept", next(iter(v.values()))))
                if hasattr(v, "index") and hasattr(v, "iloc"):  # pandas Series
                    return float(v["Intercept"] if "Intercept" in v.index else v.iloc[0])
                arr = _np.asarray(v).ravel()
                return float(arr[0]) if arr.size else np.nan

            blups = pd.Series({k: _blup_intercept(v) for k, v in re.items()}, name="blup").dropna()

            # Optional: only draw caterpillar if RE variance > 0
            make_caterpillar = hasattr(mfit, "cov_re") and float(mfit.cov_re.iloc[0,0]) > 0 and blups.size > 0
            if make_caterpillar:
                fig, save = _fig(figs, "12_mixed_effects_caterpillar", dpi=args.fig_dpi)
                ax = plt.gca()
                ss = blups.sort_values()
                ax.plot(ss.values, np.arange(len(ss)), marker="o", linestyle="none")
                ax.axvline(0, linestyle="--")
                ax.set_title("Author Random Intercepts (BLUPs)")
                ax.set_xlabel("Random intercept"); ax.set_yticks([])
                save()
            else:
                (out / "12_mixed_effects_note.txt").write_text(
                    "Skipped caterpillar: random-effects variance ~ 0 or no BLUPs (boundary/singular fit).",
                    encoding="utf-8"
                )

            # fixed effects dot-whisker (drop variance params like "Group Var")
            fe = mfit.fe_params
            ci = mfit.conf_int().loc[fe.index]
            fe_df = pd.DataFrame({"term": fe.index, "est": fe.values, "lo": ci[0].values, "hi": ci[1].values})

            fig, save = _fig(figs, "12_fixed_effects_dotwhisker", dpi=args.fig_dpi)
            ax = plt.gca()
            y = np.arange(len(fe_df))
            ax.errorbar(fe_df["est"], y,
                        xerr=[fe_df["est"]-fe_df["lo"], fe_df["hi"]-fe_df["est"]],
                        fmt='o', capsize=3)
            ax.axvline(0, linestyle="--")
            ax.set_yticks(y)
            ax.set_yticklabels(fe_df["term"])
            ax.set_title("Fixed Effects (LMM)")
            save()
        except Exception as e:
            (out / "12_mixed_effects_error.txt").write_text(f"MixedLM failed: {e}", encoding="utf-8")
    else:
        (out / "12_missing_author_column.txt").write_text("Skipped MixedLM: 'author' column not found.", encoding="utf-8")

    # Fit OLS (controls) for subsequent figures 13,14,18,20 — with centered vars
    m2 = smf.ols(
        "compound ~ C(author_gender_simple)*C(artist_gender_simple) + year_c + eval_sents_c",
        data=df
    ).fit(cov_type="HC3")

    # 13) Marginal Effects (Adjusted Predictions)
    years = np.arange(df["year"].min(), df["year"].max()+1)
    mean_eval_c = 0.0  # because we centered; mean of centered is 0
    pred_rows = []
    # Author panel
    for y in years:
        for g in ["Cisgender Man","FLINTA"]:
            row = {
                "year_c": float(y - year_mean),
                "eval_sents_c": mean_eval_c,
                "author_gender_simple": g,
                "artist_gender_simple": "Cisgender Man",
            }
            pred = m2.get_prediction(pd.DataFrame([row])).summary_frame(alpha=0.05).iloc[0]
            pred_rows.append({"panel":"author","year": y, "group": g,
                              "pred": float(pred["mean"]), "lo": float(pred["mean_ci_lower"]), "hi": float(pred["mean_ci_upper"])})
    # Artist panel
    for y in years:
        for g in ["Cisgender Man","FLINTA"]:
            row = {
                "year_c": float(y - year_mean),
                "eval_sents_c": mean_eval_c,
                "author_gender_simple": "Cisgender Man",
                "artist_gender_simple": g,
            }
            pred = m2.get_prediction(pd.DataFrame([row])).summary_frame(alpha=0.05).iloc[0]
            pred_rows.append({"panel":"artist","year": y, "group": g,
                              "pred": float(pred["mean"]), "lo": float(pred["mean_ci_lower"]), "hi": float(pred["mean_ci_upper"])})
    preds = pd.DataFrame(pred_rows)
    fig = plt.figure(figsize=(10,9))
    for i, panel in enumerate(["author","artist"], start=1):
        ax = plt.subplot(2,1,i)
        for g in ["Cisgender Man","FLINTA"]:
            sub = preds[(preds["panel"]==panel) & (preds["group"]==g)]
            ax.plot(sub["year"], sub["pred"], label=f"{panel} {g}")
            ax.fill_between(sub["year"], sub["lo"], sub["hi"], alpha=0.2)
        ax.set_title(f"Adjusted predictions vs year — {panel} panel"); ax.set_ylabel("Predicted compound"); ax.legend()
    plt.xlabel("Year"); plt.tight_layout(); plt.savefig(figs / "13_marginal_effects.png", dpi=args.fig_dpi, bbox_inches="tight"); plt.close()

    # 14) Coefficient Dot-Whisker (from m2)
    fe = m2.params; ci = m2.conf_int()
    fe_df = pd.DataFrame({"term": fe.index, "est": fe.values, "lo": ci[0].values, "hi": ci[1].values})
    fig, save = _fig(figs, "14_coef_dotwhisker", dpi=args.fig_dpi)
    ax = plt.gca()
    y = np.arange(len(fe_df))
    ax.errorbar(fe_df["est"], y, xerr=[fe_df["est"]-fe_df["lo"], fe_df["hi"]-fe_df["est"]], fmt='o', capsize=3)
    ax.axvline(0, linestyle="--"); ax.set_yticks(y, fe_df["term"]); ax.set_title("OLS Coefficients (HC3)")
    save()

    # 15) Quantile Trends (P25, P50, P75) — author and artist panels
    def quant_trend(by: str, name: str):
        g = df.groupby([by, "year"])["compound"].quantile([0.25,0.5,0.75]).unstack(level=2).reset_index().rename(columns={0.25:"p25",0.5:"p50",0.75:"p75"})
        fig = plt.figure(figsize=(10,6))
        ax = plt.gca()
        for group in ["Cisgender Man","FLINTA"]:
            sub = g[g[by]==group].sort_values("year")
            ax.plot(sub["year"], sub["p50"], label=f"{group} median")
            ax.plot(sub["year"], sub["p25"], linestyle="--")
            ax.plot(sub["year"], sub["p75"], linestyle="--")
        ax.set_title(f"Quantile trends — {by.split('_')[0].title()}")
        ax.set_xlabel("Year"); ax.set_ylabel("compound"); ax.legend()
        plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    quant_trend("author_gender_simple", "15_quantile_trends_author.png")
    quant_trend("artist_gender_simple", "15_quantile_trends_artist.png")

    # 16) Extreme Sentiment Rates Over Time
    def extreme_rates(by: str, name: str):
        rows = []
        for (yr, g), sub in df.groupby(["year", by]):
            x = pd.to_numeric(sub["compound"], errors="coerce").dropna().values
            n = len(x)
            pos = int((x >= 0.8).sum()); neg = int((x <= -0.8).sum())
            ppos = pos/n if n else np.nan; pneg = neg/n if n else np.nan
            lo1, hi1 = wilson_ci(pos, n) if n else (np.nan, np.nan)
            lo2, hi2 = wilson_ci(neg, n) if n else (np.nan, np.nan)
            rows.append({"year": yr, "group": g, "ppos": ppos, "ppos_lo": lo1, "ppos_hi": hi1, "pneg": pneg, "pneg_lo": lo2, "pneg_hi": hi2})
        dd = pd.DataFrame(rows)
        fig = plt.figure(figsize=(10,6))
        ax = plt.gca()
        for g in ["Cisgender Man","FLINTA"]:
            sub = dd[dd["group"]==g].sort_values("year")
            ax.plot(sub["year"], sub["ppos"], label=f"{g} ≥ 0.8")
            ax.fill_between(sub["year"], sub["ppos_lo"], sub["ppos_hi"], alpha=0.15)
            ax.plot(sub["year"], sub["pneg"], linestyle="--", label=f"{g} ≤ -0.8")
            ax.fill_between(sub["year"], sub["pneg_lo"], sub["pneg_hi"], alpha=0.15)
        ax.set_title("Extreme sentiment rates over time"); ax.set_xlabel("Year"); ax.set_ylabel("share"); ax.legend(ncols=2)
        plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    extreme_rates("author_gender_simple", "16_extremes_author.png")
    extreme_rates("artist_gender_simple", "16_extremes_artist.png")

    # 17) Sample Composition by Year (stacked bars)
    def stacked_counts(by: str, name: str):
        ct = df.groupby(["year", by]).size().unstack(by).fillna(0.0)[["Cisgender Man","FLINTA"]]
        fig = plt.figure(figsize=(10,6))
        ax = plt.gca()
        years = ct.index.values
        ax.bar(years, ct["Cisgender Man"].values, label="Cisgender Man")
        ax.bar(years, ct["FLINTA"].values, bottom=ct["Cisgender Man"].values, label="FLINTA")
        totals = ct.sum(axis=1).values
        for x, t in zip(years, totals):
            ax.text(x, t, f"{int(t)}", ha="center", va="bottom", fontsize=8, rotation=90)
        ax.set_title(f"Sample composition by year — {by.split('_')[0].title()}"); ax.set_xlabel("Year"); ax.set_ylabel("count"); ax.legend()
        plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    stacked_counts("author_gender_simple", "17_sample_composition_author.png")
    stacked_counts("artist_gender_simple", "17_sample_composition_artist.png")

    # 18) Binned Partial Residuals (Model Diagnostics) — centered vars
    def partial_resid_plot(var: str, name: str):
        resid = m2.resid
        if var == "year":
            x = df["year_c"].values
            beta = m2.params.get("year_c", np.nan)
            xlabel = "year (centered)"
        elif var == "eval_sents":
            x = df["eval_sents_c"].values
            beta = m2.params.get("eval_sents_c", np.nan)
            xlabel = "eval_sents (centered)"
        else:
            return
        pr = resid + beta * x
        q = pd.qcut(x, q=10, duplicates="drop")
        d = pd.DataFrame({"bin": q, "x": x, "pr": pr}).groupby("bin").agg(xm=("x","mean"), pm=("pr","mean"), se=("pr","std"))
        d["lo"] = d["pm"] - 1.96 * d["se"]/np.sqrt(d["se"].notna().sum())
        d["hi"] = d["pm"] + 1.96 * d["se"]/np.sqrt(d["se"].notna().sum())
        fig, save = _fig(figs, name, dpi=args.fig_dpi)
        ax = plt.gca()
        ax.errorbar(d["xm"], d["pm"], yerr=[d["pm"]-d["lo"], d["hi"]-d["pm"]], fmt='o', capsize=3)
        xs = np.linspace(np.nanmin(x), np.nanmax(x, initial=np.nan), 50)
        ax.plot(xs, resid.mean() + beta * xs, linestyle="--")
        ax.set_title(f"Partial residuals for {var}")
        ax.set_xlabel(xlabel); ax.set_ylabel("partial residual")
        save()
    partial_resid_plot("year", "18_partial_resid_year.png")
    partial_resid_plot("eval_sents", "18_partial_resid_eval_sents.png")

    # 19) Per-Year Δ Small Multiples
    def delta_conditional(cond_col: str, gap_col: str, name: str):
        levels = ["Cisgender Man","FLINTA"]
        fig = plt.figure(figsize=(12,5))
        for i, lvl in enumerate(levels, start=1):
            ax = plt.subplot(1,2,i)
            rows = []
            for yr, sub in df[df[cond_col]==lvl].groupby("year"):
                a = pd.to_numeric(sub.loc[sub[gap_col]=="FLINTA","compound"], errors="coerce").dropna().values
                c = pd.to_numeric(sub.loc[sub[gap_col]=="Cisgender Man","compound"], errors="coerce").dropna().values
                if len(a) >= 3 and len(c) >= 3:
                    diff = a.mean() - c.mean()
                    diffs = []
                    for _ in range(1000):
                        aa = rng.choice(a, size=len(a), replace=True); cc = rng.choice(c, size=len(c), replace=True)
                        diffs.append(aa.mean() - cc.mean())
                    lo, hi = bootstrap_ci(np.array(diffs))
                    rows.append({"year": yr, "diff": diff, "lo": lo, "hi": hi})
            d = pd.DataFrame(rows).sort_values("year")
            if not d.empty:
                ax.plot(d["year"], d["diff"]); ax.fill_between(d["year"], d["lo"], d["hi"], alpha=0.2)
            ax.axhline(0, linestyle="--"); ax.set_title(f"{cond_col.split('_')[0].title()}={lvl}")
            ax.set_xlabel("Year"); ax.set_ylabel("Δ (FLINTA − Cisgender Man)")
        plt.tight_layout(); plt.savefig(figs / name, dpi=args.fig_dpi, bbox_inches="tight"); plt.close()
    delta_conditional("artist_gender_simple", "author_gender_simple", "19_small_multiples_author_gap_by_artist.png")
    delta_conditional("author_gender_simple", "artist_gender_simple", "19_small_multiples_artist_gap_by_author.png")

    # 20) Adjusted Threshold Shares (Model-Based) — logistic regression with centered vars
    df["favourable"] = pd.to_numeric(df["compound"], errors="coerce") >= FAV_THRESHOLD
    logit = smf.glm(
        "favourable ~ C(author_gender_simple)+C(artist_gender_simple)+year_c+eval_sents_c",
        data=df, family=sm.families.Binomial()
    ).fit()
    rows = []
    for yr in years:
        for cell in CELL_ORDER:
            a, b = cell.split("→")
            row = {
                "author_gender_simple": a,
                "artist_gender_simple": b,
                "year_c": float(yr - year_mean),
                "eval_sents_c": 0.0,  # mean-centered
            }
            pr = logit.get_prediction(pd.DataFrame([row])).summary_frame(alpha=0.05).iloc[0]
            rows.append({"year": yr, "cell": cell, "p": float(pr["mean"]),
                         "lo": float(pr["mean_ci_lower"]), "hi": float(pr["mean_ci_upper"])})
    prd = pd.DataFrame(rows)
    fig, save = _fig(figs, "20_adjusted_threshold_shares.png", dpi=args.fig_dpi)
    ax = plt.gca()
    for cell in CELL_ORDER:
        sub = prd[prd["cell"]==cell]
        ax.plot(sub["year"], sub["p"], label=cell)
        ax.fill_between(sub["year"], sub["lo"], sub["hi"], alpha=0.2)
    ax.set_title(f"Model-based Pr(compound ≥ {FAV_THRESHOLD:.4f})")
    ax.set_xlabel("Year"); ax.set_ylabel("Predicted probability"); ax.legend(ncols=2)
    save()


# ────────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATION
# ────────────────────────────────────────────────────────────────────────────────

def run_part_a(args) -> None:
    res = run_spearman(args.txt_dir, args.csv, args.outdir / "part_A")
    print(f"✅ Paired reviews: {res.n}")
    print(f"Spearman ρ = {res.rho:.4f}  (p = {res.p:.2e})")
    print(f"🧩 Unmatched TXT keys: {res.unmatched_txt}")
    print(f"🧩 Unmatched CSV keys: {res.unmatched_csv}")


def run_part_b(args) -> None:
    df = load_core(args.csv, args.corpus)
    df = filter_valid_groups(df)
    out = args.outdir / "part_B"
    ensure_outdir(out)

    desc = descriptive_tables(df, out)
    print("\n=== DESCRIPTIVE STATS BY GROUP ===")
    print(desc.to_string(index=False))

    tests = effect_and_tests(df, out)
    print("\n=== T-TESTS & MANN-WHITNEY U & EFFECT SIZES ===")
    print(tests.to_string(index=False))

    anova_df, tukey_df = anova_and_tukey(df, out)
    print("\n=== TWO-WAY ANOVA ON COMPOUND (2x2) ===")
    print(anova_df.to_string(index=False))
    print("\n=== TUKEY HSD (compound, 4 groups) ===")
    print(tukey_df.to_string(index=False))

    trends = temporal_trends(df, out)
    print("\n=== TEMPORAL TRENDS (yearly mean compound) ===")
    print(trends.to_string(index=False))

    summ1, summ2 = regressions(df, out)
    print("\n=== REGRESSION: SIMPLE LINEAR (2x2, HC3) ===")
    print(summ1.to_string(index=False))
    print("\n=== REGRESSION: INTERACTION + CONTROLS (2x2, HC3) ===")
    print(summ2.to_string(index=False))

    dist = distribution_tests(df, out)
    print("\n=== DISTRIBUTION COMPARISONS (KS & Levene) ===")
    print(dist.to_string(index=False))

    th_info, props_df, or_df = compute_threshold_and_or(df, args.txt_dir, out)
    print(f"\n=== THRESHOLD & ODDS RATIOS (compound > {th_info.threshold:.4f}) ===")
    print(f"Strata contributing to threshold: {th_info.n_strata_used}/{th_info.strata_target}")
    print("\nFavourable proportions by group:")
    print(props_df.to_string(index=False))
    print("\nOdds ratios (Haldane–Anscombe, 95% CI):")
    print(or_df.to_string(index=False))

    maybe_plots(df, out, args.plots)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RA Review Analysis Runner")
    p.add_argument("--txt-dir", type=Path, default=Path("gold_sampled_regression_texts"))
    p.add_argument("--csv", type=Path, default=Path("cache/ra_sentiment.csv"))
    p.add_argument("--corpus", type=Path, default=Path("cache/corpus_cache.json"))
    p.add_argument("--outdir", type=Path, default=Path("analysis_outputs"))
    p.add_argument("--run", nargs="+", choices=["A","B","C"], default=["A","B","C"],
                   help="Which parts to run")
    p.add_argument("--save-tables", action="store_true", default=True,
                   help="(kept for backwards-compat; tables are always saved)")
    p.add_argument("--plots", action="store_true", help="Save basic PNG plots (Part B)")
    p.add_argument("--fig-dpi", type=int, default=160, help="Figure DPI for Part C")
    p.add_argument("--log", default="ERROR", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log).upper(), logging.INFO),
        format="%(levelname)s: %(message)s"
    )
    ensure_outdir(args.outdir)

    if "A" in args.run:
        run_part_a(args)
    if "B" in args.run:
        run_part_b(args)
    if "C" in args.run:
        run_part_c(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
