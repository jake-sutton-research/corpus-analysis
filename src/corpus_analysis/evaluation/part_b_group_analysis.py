"""Part B: group analysis on the sentiment scores (four author-gender x artist-gender cells).

Descriptives, Welch t-tests, Mann-Whitney U, Cohen's d, Hedges' g, Benjamini-Hochberg adjustment,
two-way ANOVA, Tukey HSD, temporal trends, OLS with HC3 errors, Kolmogorov-Smirnov and Levene tests,
favourability threshold, proportions and odds ratios, optional basic plots.
Moved unchanged from ra_analysis_runner.py.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from corpus_analysis.evaluation.stats_helpers import (
    clean_xy,
    cohens_d,
    describe_series,
    ensure_outdir,
    hedges_g,
    norm_id,
    save_table,
    simplify_gender,
)

# Optional plotting (import lazily if requested); maybe_plots() rebinds this name, as in the original file
plt = None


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
