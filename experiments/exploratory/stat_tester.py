"""Earlier form of analysis Parts A and B (was: stat_tester.py).

Status: historical implementation. Same functions as corpus_analysis.evaluation with the older group labels
(Cis->Cis, ...). Kept whole and self-contained. The current implementation is ra_analysis_runner.py.
Run: python stat_tester.py --help
"""
from pathlib import Path

import argparse
import csv
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from corpus_analysis import paths
from corpus_analysis.config import fix_enabled

# Optional plotting (import lazily if requested)
plt = None

pd.options.mode.copy_on_write = True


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
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    if not corpus_json.exists():
        raise FileNotFoundError(f"Missing JSON: {corpus_json}")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    raw = json.load(open(corpus_json, encoding="utf-8"))
    text_map = {k: v.get("processed_content", "") for k, v in raw.items()}
    df["text"] = df["review_id"].map(text_map)
    df["year"] = df["date"].dt.year
    # Collapse gender categories
    df["author_gender_simple"] = df["author_gender"].map(simplify_gender)
    df["artist_gender_simple"]  = df["artist_gender"].map(simplify_gender)
    # Build the 4-cell grouping on simplified genders
    df["group"] = pd.Series(index=df.index, dtype="object")
    df.loc[
        (df.author_gender_simple == "Cisgender Man") & (df.artist_gender_simple == "Cisgender Man"),
        "group"
    ] = "Cis→Cis"
    df.loc[
        (df.author_gender_simple == "Cisgender Man") & (df.artist_gender_simple == "FLINTA"),
        "group"
    ] = "Cis→FLINTA"
    df.loc[
        (df.author_gender_simple == "FLINTA") & (df.artist_gender_simple == "Cisgender Man"),
        "group"
    ] = "FLINTA→Cis"
    df.loc[
        (df.author_gender_simple == "FLINTA") & (df.artist_gender_simple == "FLINTA"),
        "group"
    ] = "FLINTA→FLINTA"
    return df


def filter_valid_groups(df: pd.DataFrame) -> pd.DataFrame:
    valid_groups = {"Cis→Cis", "Cis→FLINTA", "FLINTA→Cis", "FLINTA→FLINTA"}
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
        ("Cis→Cis", "Cis→FLINTA"),
        ("FLINTA→Cis", "FLINTA→FLINTA"),
        ("Cis→Cis", "FLINTA→Cis"),
        ("Cis→FLINTA", "FLINTA→FLINTA"),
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
    tukey_df = pd.DataFrame(
        np.column_stack([tk._multicomp.pairindices, tk.meandiffs, tk.pvalues, tk.reject]),
        columns=["i1", "i2", "mean_diff", "p_value", "reject"]
    )
    # map indices to group labels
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
        ("Cis→Cis", "Cis→FLINTA"),
        ("FLINTA→Cis", "FLINTA→FLINTA"),
        ("Cis→Cis", "FLINTA→Cis"),
        ("Cis→FLINTA", "FLINTA→FLINTA"),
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
    valid_groups = ["Cis→Cis", "Cis→FLINTA", "FLINTA→Cis", "FLINTA→FLINTA"]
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
        ("Cis→Cis", "Cis→FLINTA"),
        ("FLINTA→Cis", "FLINTA→FLINTA"),
        ("Cis→Cis", "FLINTA→Cis"),
        ("Cis→FLINTA", "FLINTA→FLINTA"),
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
            import matplotlib.pyplot as plt  # noqa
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
    # 2) Yearly mean lineplot (by group) — saved per group for simplicity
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

    #anova_df, tukey_df = anova_and_tukey(df, out)
    #print("\n=== TWO-WAY ANOVA ON COMPOUND (2x2) ===")
    #print(anova_df.to_string(index=False))
    #print("\n=== TUKEY HSD (compound, 4 groups) ===")
    #print(tukey_df.to_string(index=False))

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
    p.add_argument("--txt-dir", type=Path, default=Path(paths.GOLD_TEXTS_DIR))
    p.add_argument("--csv", type=Path, default=Path(paths.RA_SENTIMENT_CSV))
    p.add_argument("--corpus", type=Path, default=Path(paths.CORPUS_CACHE_JSON))
    p.add_argument("--outdir", type=Path, default=Path(paths.RESULTS_DIR))
    # FIX F7: this historical script has no Part C; its default was "C", which ended in a NameError.
    p.add_argument("--run", nargs="+", choices=(["A","B"] if fix_enabled("F7") else ["A","B", "C"]), default=(["A","B"] if fix_enabled("F7") else ["C"]),
                   help="Which parts to run")
    p.add_argument("--save-tables", action="store_true", default=True,
                   help="(kept for backwards-compat; tables are always saved)")
    p.add_argument("--plots", action="store_true", help="Save basic PNG plots")
    p.add_argument("--log", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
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


