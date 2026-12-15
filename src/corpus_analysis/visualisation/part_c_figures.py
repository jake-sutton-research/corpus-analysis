"""Part C: the 20 numbered figure / analysis steps written under <outdir>/part_C.

Moved unchanged from ra_analysis_runner.py. `plt` is imported lazily by _ensure_matplotlib(), as in the original.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from corpus_analysis.evaluation.part_b_group_analysis import (
    compute_threshold_and_or,
    filter_valid_groups,
    load_core,
)
from corpus_analysis.config import fix_enabled
from corpus_analysis.evaluation.stats_helpers import (
    CELL_ORDER,
    FAV_THRESHOLD,
    PALETTE,
    bootstrap_ci,
    cohens_d,
    ecdf,
    ensure_outdir,
    log_or_ci,
    wilson_ci,
)

# Optional plotting (import lazily if requested)
plt = None

def _ensure_matplotlib():
    global plt
    if plt is None:
        import matplotlib.pyplot as _plt  # noqa: F401
        globals()["plt"] = _plt


def _fig(outdir: Path, name: str, dpi: int = 160):
    ensure_outdir(outdir)
    fig = plt.figure(figsize=(10, 6))
    if fix_enabled("F16") and name.endswith(".png"):
        name = name[:-4]  # FIX F16: three callers pass a name that already ends in .png, giving "….png.png"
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

    # FIX F21: Part B counts a review as favourable when compound > the threshold it computes from the human-scored
    # sample; Part C used compound >= the fixed constant 0.1137. With the correction on, Part C uses Part B's rule.
    fav_threshold, fav_sign = FAV_THRESHOLD, "≥"
    if fix_enabled("F21"):
        import tempfile
        with tempfile.TemporaryDirectory() as _tmp:   # the tables this helper saves belong to Part B; discard them here
            fav_threshold = compute_threshold_and_or(df, args.txt_dir, Path(_tmp))[0].threshold
        fav_sign = ">"

    def _is_favourable(series):
        v = pd.to_numeric(series, errors="coerce")
        return v > fav_threshold if fav_sign == ">" else v >= fav_threshold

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
    df["favourable"] = _is_favourable(df["compound"])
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
                # FIX F13: take the single value explicitly; int(Series) is an error on pandas 3. Same numbers on pandas 2.
                a = int(sa["s"].iloc[0]); b = int(sa["n"].iloc[0] - sa["s"].iloc[0])
                c = int(sb["s"].iloc[0]); d = int(sb["n"].iloc[0] - sb["s"].iloc[0])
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
    ax1.set_title(f"Favourable Share Over Time (threshold={fav_threshold:.4f})")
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
        ax.axvline(fav_threshold, linestyle="--", linewidth=1)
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
        ax1.axvline(fav_threshold, linestyle="--"); ax1.axvline(0, linestyle="--")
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
    df["favourable"] = _is_favourable(df["compound"])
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
    ax.set_title(f"Model-based Pr(compound {fav_sign} {fav_threshold:.4f})")
    ax.set_xlabel("Year"); ax.set_ylabel("Predicted probability"); ax.legend(ncols=2)
    save()
