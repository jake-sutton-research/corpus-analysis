"""Shared helpers for the group analysis: identifier normalisation, descriptive statistics,
effect sizes (Cohen's d, Hedges' g), confidence intervals (Wilson, log odds ratio, bootstrap),
ECDF, gender simplification, table writer, and the constants shared by Parts B and C.

Moved unchanged from ra_analysis_runner.py. Importing this module sets two global options exactly
as the original file did on import: FutureWarning is silenced and pandas copy-on-write is enabled.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import scipy.stats as stats
import warnings



warnings.simplefilter(action="ignore", category=FutureWarning)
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
