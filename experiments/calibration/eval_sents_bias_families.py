#!/usr/bin/env python3
"""Fisher weighting versus five bias families (was: plot_eval_sents_vs_human_scores.py; it draws no plots).

Status: alternative approach. Linear, quadratic, saturating, saturating-power and asymmetric bias terms; coarse and
fine grids, bootstrap intervals for Kendall tau, random split, repeated k-fold, timing benchmark.
Switches are the constants at the top of this file.  Run: python plot_eval_sents_vs_human_scores.py
"""
# Fisher (scale-only) vs MULTI Fisher+Bias variants — COARSE→FINE, selective FINE:
# - Hardcoded paths
# - Families: Fisher, Linear, Quadratic, Saturating (tanh), Saturating^p (power), Asymmetric (pos/neg betas)
# - COARSE ➜ (select best families) ➜ FINE (keeps m fractional)
# - Bias terms are **centered at es0=0** so that adjusted(c=0, es=0) == 0
# - Bootstrap CIs + paired Δτ vs Fisher on full data (optional)
# - RANDOM train/test split (tune on train via coarse➜fine, eval on test) (optional)
# - Repeated k-fold CV (per-fold coarse➜fine) to choose robustly among SELECTED families (optional)
#
# Selection rule for FINE: always include Fisher + top-K bias families by COARSE τ (or Δ over Fisher).
# Final decision (conservative): among families run through CV, pick the one with *largest mean CV Δτ*
# whose 90% CV interval lower bound > 0. Otherwise, deploy Fisher.

from __future__ import annotations
import re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from corpus_analysis import paths

# ========= PATHS =========
TEXTS_DIR = Path(paths.GOLD_TEXTS_DIR)
CSV_PATH  = Path(paths.RA_SENTIMENT_CSV)

# ========= TOGGLES =========
ENABLE = {
    "fisher": True,
    "linear": False,
    "quadratic": False,  # heavy
    "sat": False,
    "satp": False,        # heavy
    "asym": False         # heavy
}
RUN_BENCH        = True          # micro-benchmark a tiny slice to see per-fit time on your machine
DO_BOOTSTRAP     = True          # CI for τ and paired Δτ on full data
RUN_RANDOM_SPLIT = True          # random train/test experiment
RUN_CV           = True          # repeated k-fold CV (per-fold coarse➜fine)

# ========= FINE SELECTION FROM COARSE =========
TOP_K_FINE_BIAS      = 2         # run FINE only for these many best bias families (Fisher always included)
USE_DELTA_OVER_BASE  = True      # rank bias families by (τ_family − τ_fisher) if True, else by τ_family
MIN_COARSE_DELTA     = 0.0       # require at least this Δ over Fisher to be eligible (set 0.0 to allow ties)

# ========= COARSE GRIDS (wide but trimmed) =========
K_GRID_A     = np.round(np.arange(0.6, 1.61, 0.10), 2)             # 0.60..1.60
M_GRID_A     = np.round(np.arange(7.0, 10.1, 0.5), 2)              # 7.0..10.0

# Linear: beta1 * (es - m)
BETA1_LIN_A  = np.round(np.arange(-0.20, 0.201, 0.02), 3)

# Quadratic: beta1 * d + beta2 * d^2
BETA1_QUAD_A = np.round(np.arange(-0.20, 0.201, 0.03), 3)
BETA2_QUAD_A = np.round(np.arange(-0.020, 0.0201, 0.004), 3)

# Saturating: beta * tanh(alpha*d)  (beta ≥ 0; sign comes from tanh)
BETA_SAT_A   = np.round(np.arange(0.04, 0.161, 0.02), 2)           # 0.04..0.16
ALPHA_SAT_A  = np.round(np.arange(0.80, 1.41, 0.10), 2)            # 0.80..1.40

# Saturating^p: beta * tanh(alpha * sign(d)*|d|^p)
P_POW_A      = np.round(np.array([0.6, 0.8, 1.0, 1.2, 1.5]), 2)
BETA_POW_A   = BETA_SAT_A
ALPHA_POW_A  = ALPHA_SAT_A

# Asymmetric: 1[c>=0]*beta_pos*tanh(alpha*d) + 1[c<0]*beta_neg*tanh(alpha*d)
BETA_POS_ASYM_A = np.round(np.arange(0.04, 0.161, 0.02), 2)
BETA_NEG_ASYM_A = np.round(np.arange(0.04, 0.161, 0.02), 2)
ALPHA_ASYM_A    = np.round(np.arange(0.80, 1.41, 0.10), 2)

# ========= FINE SPANS around COARSE winners =========
K_FINE_HALF,     K_FINE_STEP     = 0.15, 0.02
M_FINE_HALF,     M_FINE_STEP     = 0.40, 0.10
BETA_FINE_HALF,  BETA_FINE_STEP  = 0.03, 0.005
BETA1_FINE_HALF, BETA1_FINE_STEP = 0.05, 0.01
BETA2_FINE_HALF, BETA2_FINE_STEP = 0.010, 0.002
ALPHA_FINE_HALF, ALPHA_FINE_STEP = 0.20, 0.05
P_FINE_HALF,     P_FINE_STEP     = 0.20, 0.10

# ========= CV FINE SPANS (per fold; slightly coarser for speed) =========
K_CV_HALF,     K_CV_STEP     = 0.10, 0.10
M_CV_HALF,     M_CV_STEP     = 0.25, 0.25
BETA_CV_HALF,  BETA_CV_STEP  = 0.02, 0.01
BETA1_CV_HALF, BETA1_CV_STEP = 0.05, 0.02
BETA2_CV_HALF, BETA2_CV_STEP = 0.010, 0.004
ALPHA_CV_HALF, ALPHA_CV_STEP = 0.10, 0.05
P_CV_HALF,     P_CV_STEP     = 0.10, 0.10

# ========= BOUNDS (for clamping fine grids) =========
K_MIN, K_MAX = 0.2, 5.0
M_MIN, M_MAX = 0.0, 50.0
BETA_MIN, BETA_MAX = -0.5, 0.5     # for signed betas (linear/quadratic)
BETA0_MIN, BETA0_MAX = 0.0, 0.5    # for nonnegative betas (sat/sat^p/asym)
ALPHA_MIN, ALPHA_MAX = 0.2, 3.0
P_MIN, P_MAX = 0.3, 4.0

# ========= EVAL SETTINGS =========
CONF = 0.95
B    = 2000
SEED = 123
TEST_FRACTION = 0.20
CV_FOLDS   = 5      # tweak up (e.g., 5–7) for more stability
CV_REPEATS = 5

SCORE_RE = re.compile(r"^\s*Score:\s*([-+]?\d*\.?\d+)\s*$")

# Bias anchor: ensure adjusted(c=0, es=0) == 0 by centering bias at es0
BIAS_ANCHOR_ES0 = 0.0

# ---------- IO / join ----------
def reviewid_key(s: str) -> str: return str(s).split("::", 1)[0]
def filename_key(s: str) -> str: return s.split("__", 1)[0]

def read_score(p: Path) -> float | None:
    try:
        with p.open("r", encoding="utf-8") as f:
            line = f.readline().strip()
    except Exception as e:
        print(f"[WARN] read fail {p}: {e}", file=sys.stderr)
        return None
    m = SCORE_RE.match(line or "")
    if not m:
        print(f"[WARN] no 'Score:' in {p.name}", file=sys.stderr)
        return None
    try:
        return float(m.group(1))
    except Exception:
        print(f"[WARN] bad score in {p.name}: {m.group(1)!r}", file=sys.stderr)
        return None

def load_joined() -> pd.DataFrame:
    if not TEXTS_DIR.is_dir(): print(f"[ERR] missing dir {TEXTS_DIR}", file=sys.stderr); sys.exit(1)
    if not CSV_PATH.is_file(): print(f"[ERR] missing csv {CSV_PATH}", file=sys.stderr); sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    need = {"review_id","eval_sents","compound"}
    if not need.issubset(df.columns):
        print(f"[ERR] CSV must contain {need}", file=sys.stderr); sys.exit(1)

    df["key"] = df["review_id"].astype(str).apply(reviewid_key)
    df["eval_sents"] = pd.to_numeric(df["eval_sents"], errors="coerce")
    df["compound"]   = pd.to_numeric(df["compound"], errors="coerce").clip(-1, 1)
    df = df.dropna(subset=["eval_sents","compound"])
    df_csv = df.drop_duplicates("key", keep="first")[["key","eval_sents","compound"]]

    rows, miss_score, miss_match = [], 0, 0
    for p in sorted(TEXTS_DIR.glob("*.txt")):
        s = read_score(p)
        if s is None: miss_score += 1; continue
        key = filename_key(p.name)
        m = df_csv[df_csv["key"] == key]
        if m.empty: miss_match += 1; continue
        rows.append({
            "key": key, "filename": p.name, "score": float(s),
            "eval_sents": float(m["eval_sents"].iloc[0]),
            "compound": float(m["compound"].iloc[0]),
        })
    if miss_score or miss_match:
        print(f"[INFO] skipped {miss_score} no/invalid score; {miss_match} no CSV match.", file=sys.stderr)
    out = pd.DataFrame(rows)
    if out.empty: print("[ERR] no matched rows", file=sys.stderr); sys.exit(2)
    return out

# ---------- utils ----------
def grid_around(center: float, half: float, step: float, lo: float, hi: float):
    start = max(lo, center - half)
    stop  = min(hi, center + half)
    vals = np.arange(start, stop + 1e-12, step)
    dec = max(0, int(np.ceil(-np.log10(step))) if step < 1 else 0)
    return np.round(vals, dec)

def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))

def kendall(a, b) -> float:
    t, _ = kendalltau(a, b)
    return float(t) if np.isfinite(t) else -np.inf

# ---------- models ----------
def fisher_adjust(c, es, k, m):
    """Fisher scale-only (already satisfies adjusted(0, es)=0)."""
    c = np.clip(c, -0.999999, 0.999999)
    w = sigmoid(k * (es - m))
    return np.tanh(np.arctanh(c) * w)

# Biases in Fisher space — **centered at es0**:
# u' = w*atanh(c) + [bias(es) - bias(es0)];   adjusted = tanh(u')
def bias_linear(es, m, beta1, es0=BIAS_ANCHOR_ES0):
    # beta1 * ((es - m) - (es0 - m)) = beta1 * (es - es0)
    return beta1 * (np.asarray(es, float) - es0)

def bias_quadratic(es, m, beta1, beta2, es0=BIAS_ANCHOR_ES0):
    d  = np.asarray(es, float) - m
    d0 = es0 - m
    return beta1*(d - d0) + beta2*(d**2 - d0**2)

def bias_saturating(es, m, beta, alpha, es0=BIAS_ANCHOR_ES0):
    d  = np.asarray(es, float) - m
    d0 = es0 - m
    return beta * (np.tanh(alpha*d) - np.tanh(alpha*d0))

def bias_saturating_power(es, m, beta, alpha, p, es0=BIAS_ANCHOR_ES0):
    d  = np.asarray(es, float) - m
    d0 = es0 - m
    g  = np.sign(d)  * (np.abs(d)  ** p)
    g0 = np.sign(d0) * (np.abs(d0) ** p)
    return beta * (np.tanh(alpha*g) - np.tanh(alpha*g0))

def bias_asymmetric(es, m, c, beta_pos, beta_neg, alpha, es0=BIAS_ANCHOR_ES0):
    d  = np.asarray(es, float) - m
    d0 = es0 - m
    bump  = np.tanh(alpha * d)
    bump0 = np.tanh(alpha * d0)                   # constant wrt es
    beta  = np.where(c >= 0, beta_pos, beta_neg)  # c-dependent
    return beta * (bump - bump0)

def apply_bias(c, es, k, m, bias_val):
    c = np.clip(c, -0.999999, 0.999999)
    w = sigmoid(k * (es - m))
    return np.tanh(np.arctanh(c) * w + bias_val)

# ---------- parsimony tie-breakers ----------
def better_base(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    return a if a["tau"] >= b["tau"] else b

def better_lin(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    if a["tau"] > b["tau"] + 1e-12: return a
    if b["tau"] > a["tau"] + 1e-12: return b
    return a if abs(a["beta1"]) <= abs(b["beta1"]) else b

def better_quad(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    if a["tau"] > b["tau"] + 1e-12: return a
    if b["tau"] > a["tau"] + 1e-12: return b
    wa = abs(a["beta1"]) + 2*abs(a["beta2"])
    wb = abs(b["beta1"]) + 2*abs(b["beta2"])
    return a if wa <= wb else b

def better_sat(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    if a["tau"] > b["tau"] + 1e-12: return a
    if b["tau"] > a["tau"] + 1e-12: return b
    if abs(a["beta"]) != abs(b["beta"]):
        return a if abs(a["beta"]) < abs(b["beta"]) else b
    da, db = abs(a["alpha"] - 1.0), abs(b["alpha"] - 1.0)
    return a if da <= db else b

def better_pow(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    if a["tau"] > b["tau"] + 1e-12: return a
    if b["tau"] > a["tau"] + 1e-12: return b
    if abs(a["beta"]) != abs(b["beta"]):
        return a if abs(a["beta"]) < abs(b["beta"]) else b
    pa, pb = abs(a["p"] - 1.0), abs(b["p"] - 1.0)
    if pa != pb: return a if pa < pb else b
    da, db = abs(a["alpha"] - 1.0), abs(b["alpha"] - 1.0)
    return a if da <= db else b

def better_asym(a: dict | None, b: dict | None) -> dict:
    if a is None: return b
    if b is None: return a
    if a["tau"] > b["tau"] + 1e-12: return a
    if b["tau"] > a["tau"] + 1e-12: return b
    ma = max(abs(a["beta_pos"]), abs(a["beta_neg"]))
    mb = max(abs(b["beta_pos"]), abs(b["beta_neg"]))
    if ma != mb: return a if ma < mb else b
    da = abs(a["beta_pos"] - a["beta_neg"])
    db = abs(b["beta_pos"] - b["beta_neg"])
    if da != db: return a if da < db else b
    aa, ab = abs(a["alpha"] - 1.0), abs(b["alpha"] - 1.0)
    return a if aa <= ab else b

# ---------- searches ----------
def search_fisher(df, k_grid, m_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            yhat = fisher_adjust(cp, es, k, m)
            tau = kendall(yhat, y)
            cand = {"tau": float(tau), "k": float(k), "m": float(m)}
            best = better_base(best, cand)
    return best

def search_linear(df, k_grid, m_grid, beta1_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            for b1 in beta1_grid:
                yhat = apply_bias(cp, es, k, m, bias_linear(es, m, b1))
                tau = kendall(yhat, y)
                cand = {"tau": float(tau), "k": float(k), "m": float(m), "beta1": float(b1)}
                best = better_lin(best, cand)
    return best

def search_quadratic(df, k_grid, m_grid, beta1_grid, beta2_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            for b1 in beta1_grid:
                for b2 in beta2_grid:
                    yhat = apply_bias(cp, es, k, m, bias_quadratic(es, m, b1, b2))
                    tau = kendall(yhat, y)
                    cand = {"tau": float(tau), "k": float(k), "m": float(m), "beta1": float(b1), "beta2": float(b2)}
                    best = better_quad(best, cand)
    return best

def search_saturating(df, k_grid, m_grid, beta_grid, alpha_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            for beta in beta_grid:
                for alpha in alpha_grid:
                    yhat = apply_bias(cp, es, k, m, bias_saturating(es, m, beta, alpha))
                    tau = kendall(yhat, y)
                    cand = {"tau": float(tau), "k": float(k), "m": float(m), "beta": float(beta), "alpha": float(alpha)}
                    best = better_sat(best, cand)
    return best

def search_power_saturating(df, k_grid, m_grid, beta_grid, alpha_grid, p_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            for beta in beta_grid:
                for alpha in alpha_grid:
                    for p in p_grid:
                        yhat = apply_bias(cp, es, k, m, bias_saturating_power(es, m, beta, alpha, p))
                        tau = kendall(yhat, y)
                        cand = {"tau": float(tau), "k": float(k), "m": float(m),
                                "beta": float(beta), "alpha": float(alpha), "p": float(p)}
                        best = better_pow(best, cand)
    return best

def search_asymmetric(df, k_grid, m_grid, beta_pos_grid, beta_neg_grid, alpha_grid):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    best = None
    for k in k_grid:
        for m in m_grid:
            for bp in beta_pos_grid:
                for bn in beta_neg_grid:
                    for alpha in alpha_grid:
                        yhat = apply_bias(cp, es, k, m, bias_asymmetric(es, m, cp, bp, bn, alpha))
                        tau = kendall(yhat, y)
                        cand = {"tau": float(tau), "k": float(k), "m": float(m),
                                "beta_pos": float(bp), "beta_neg": float(bn), "alpha": float(alpha)}
                        best = better_asym(best, cand)
    return best

# ---------- bootstrap ----------
def bootstrap_tau(yhat, y, B=B, conf=CONF, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    vals = np.array([kendall(yhat[I], y[I]) for I in idx], dtype=float)
    vals = vals[np.isfinite(vals)]
    a = 1.0 - conf
    lo = float(np.quantile(vals, a/2.0)) if vals.size else float("nan")
    hi = float(np.quantile(vals, 1.0 - a/2.0)) if vals.size else float("nan")
    return lo, hi

def paired_bootstrap_delta_tau(yhat_new, yhat_base, y, B=B, conf=CONF, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    deltas = np.array([kendall(yhat_new[I], y[I]) - kendall(yhat_base[I], y[I]) for I in idx], dtype=float)
    a = 1.0 - conf
    lo, hi = np.percentile(deltas, [100*(a/2.0), 100*(1.0 - a/2.0)])
    p_pos = float((deltas > 0).mean())
    return float(deltas.mean()), float(lo), float(hi), p_pos

# ---------- splits/CV ----------
def random_train_test_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION, seed: int = SEED):
    n = len(df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(1, int(round(test_fraction * n)))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

def kfold_indices(n, k, repeats, seed):
    rng = np.random.default_rng(seed)
    for r in range(repeats):
        perm = rng.permutation(n)
        sizes = [(n + i) // k for i in range(k)]
        start = 0
        for fsize in sizes:
            val_idx = perm[start:start+fsize]
            train_idx = np.setdiff1d(perm, val_idx, assume_unique=False)
            start += fsize
            yield r, train_idx, val_idx

# ---------- micro-benchmark ----------
def time_one_family(df):
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)
    ks = K_GRID_A[:3]; ms = M_GRID_A[:3]; bs = BETA_SAT_A[:3]; al = ALPHA_SAT_A[:3]
    t0 = time.perf_counter(); cnt = 0
    for k in ks:
        for m in ms:
            for b in bs:
                for a in al:
                    _ = np.tanh(np.arctanh(np.clip(cp, -0.999999, 0.999999)) *
                                (1/(1+np.exp(-np.clip(k*(es-m), -50, 50)))) + b*(np.tanh(a*(es-m)) - np.tanh(a*(0 - m))))
                    cnt += 1
    dt = time.perf_counter() - t0
    print(f"[bench] {cnt} fits took {dt:.3f}s → {dt/cnt:.6f}s per fit on your machine.")

# ---------- selection helpers ----------
def rank_for_fine(coarse_results: dict, fisher_tau: float):
    """Return list of families (bias-only) sorted best→worst based on COARSE ranking criterion."""
    items = []
    for fam, res in coarse_results.items():
        if fam == "fisher": continue
        if res is None: continue
        score = (res["tau"] - fisher_tau) if USE_DELTA_OVER_BASE else res["tau"]
        items.append((fam, score, res["tau"]))
    items.sort(key=lambda x: x[1], reverse=True)
    if USE_DELTA_OVER_BASE:
        items = [t for t in items if t[1] >= MIN_COARSE_DELTA]
    return [fam for fam, _, _ in items[:TOP_K_FINE_BIAS]]

def build_fine_grids_from_winner(fam: str, winner: dict):
    """Return tuple of fine grids for the given family."""
    Kf = grid_around(winner["k"], K_FINE_HALF, K_FINE_STEP, K_MIN, K_MAX)
    Mf = grid_around(winner["m"], M_FINE_HALF, M_FINE_STEP, M_MIN, M_MAX)
    if fam == "fisher":
        return (Kf, Mf)
    if fam == "linear":
        B1 = grid_around(winner["beta1"], BETA1_FINE_HALF, BETA1_FINE_STEP, BETA_MIN, BETA_MAX)
        return (Kf, Mf, B1)
    if fam == "quadratic":
        B1 = grid_around(winner["beta1"], BETA1_FINE_HALF, BETA1_FINE_STEP, BETA_MIN, BETA_MAX)
        B2 = grid_around(winner["beta2"], BETA2_FINE_HALF, BETA2_FINE_STEP, BETA_MIN, BETA_MAX)
        return (Kf, Mf, B1, B2)
    if fam == "sat":
        B  = grid_around(winner["beta"],  BETA_FINE_HALF,  BETA_FINE_STEP,  BETA0_MIN, BETA0_MAX)
        A  = grid_around(winner["alpha"], ALPHA_FINE_HALF, ALPHA_FINE_STEP, ALPHA_MIN, ALPHA_MAX)
        return (Kf, Mf, B, A)
    if fam == "satp":
        B  = grid_around(winner["beta"],  BETA_FINE_HALF,  BETA_FINE_STEP,  BETA0_MIN, BETA0_MAX)
        A  = grid_around(winner["alpha"], ALPHA_FINE_HALF, ALPHA_FINE_STEP, ALPHA_MIN, ALPHA_MAX)
        P  = grid_around(winner["p"],     P_FINE_HALF,     P_FINE_STEP,     P_MIN,     P_MAX)
        return (Kf, Mf, B, A, P)
    if fam == "asym":
        Bp = grid_around(winner["beta_pos"], BETA_FINE_HALF, BETA_FINE_STEP, BETA0_MIN, BETA0_MAX)
        Bn = grid_around(winner["beta_neg"], BETA_FINE_HALF, BETA_FINE_STEP, BETA0_MIN, BETA0_MAX)
        A  = grid_around(winner["alpha"],    ALPHA_FINE_HALF, ALPHA_FINE_STEP, ALPHA_MIN, ALPHA_MAX)
        return (Kf, Mf, Bp, Bn, A)
    raise ValueError(f"Unknown family: {fam}")

def family_predict(fam: str, params: dict, cp, es):
    if fam == "fisher":
        return fisher_adjust(cp, es, params["k"], params["m"])
    if fam == "linear":
        return apply_bias(cp, es, params["k"], params["m"], bias_linear(es, params["m"], params["beta1"]))
    if fam == "quadratic":
        return apply_bias(cp, es, params["k"], params["m"], bias_quadratic(es, params["m"], params["beta1"], params["beta2"]))
    if fam == "sat":
        return apply_bias(cp, es, params["k"], params["m"], bias_saturating(es, params["m"], params["beta"], params["alpha"]))
    if fam == "satp":
        return apply_bias(cp, es, params["k"], params["m"], bias_saturating_power(es, params["m"], params["beta"], params["alpha"], params["p"]))
    if fam == "asym":
        return apply_bias(cp, es, params["k"], params["m"], bias_asymmetric(es, params["m"], cp, params["beta_pos"], params["beta_neg"], params["alpha"]))
    raise ValueError(f"Unknown family: {fam}")

# ---------- main ----------
def main():
    df = load_joined()
    print(f"[OK] matched rows: {len(df)}")

    if RUN_BENCH:
        time_one_family(df)

    # ===== COARSE (full data) =====
    coarse = {}
    if ENABLE["fisher"]:
        coarse["fisher"] = search_fisher(df, K_GRID_A, M_GRID_A)
        print(f"COARSE Fisher  : τ={coarse['fisher']['tau']:.4f} at k={coarse['fisher']['k']}, m={coarse['fisher']['m']}")
    if ENABLE["linear"]:
        coarse["linear"] = search_linear(df, K_GRID_A, M_GRID_A, BETA1_LIN_A)
        print(f"COARSE Linear  : τ={coarse['linear']['tau']:.4f} at k={coarse['linear']['k']}, m={coarse['linear']['m']}, beta1={coarse['linear']['beta1']:+.3f}")
    if ENABLE["quadratic"]:
        coarse["quadratic"] = search_quadratic(df, K_GRID_A, M_GRID_A, BETA1_QUAD_A, BETA2_QUAD_A)
        print(f"COARSE Quad    : τ={coarse['quadratic']['tau']:.4f} at k={coarse['quadratic']['k']}, m={coarse['quadratic']['m']}, "
              f"beta1={coarse['quadratic']['beta1']:+.3f}, beta2={coarse['quadratic']['beta2']:+.3f}")
    if ENABLE["sat"]:
        coarse["sat"] = search_saturating(df, K_GRID_A, M_GRID_A, BETA_SAT_A, ALPHA_SAT_A)
        print(f"COARSE Sat     : τ={coarse['sat']['tau']:.4f} at k={coarse['sat']['k']}, m={coarse['sat']['m']}, "
              f"beta={coarse['sat']['beta']:+.3f}, alpha={coarse['sat']['alpha']:.2f}")
    if ENABLE["satp"]:
        coarse["satp"] = search_power_saturating(df, K_GRID_A, M_GRID_A, BETA_POW_A, ALPHA_POW_A, P_POW_A)
        print(f"COARSE Sat^p   : τ={coarse['satp']['tau']:.4f} at k={coarse['satp']['k']}, m={coarse['satp']['m']}, "
              f"beta={coarse['satp']['beta']:+.3f}, alpha={coarse['satp']['alpha']:.2f}, p={coarse['satp']['p']:.2f}")
    if ENABLE["asym"]:
        coarse["asym"] = search_asymmetric(df, K_GRID_A, M_GRID_A, BETA_POS_ASYM_A, BETA_NEG_ASYM_A, ALPHA_ASYM_A)
        print(f"COARSE Asym    : τ={coarse['asym']['tau']:.4f} at k={coarse['asym']['k']}, m={coarse['asym']['m']}, "
              f"beta_pos={coarse['asym']['beta_pos']:+.3f}, beta_neg={coarse['asym']['beta_neg']:+.3f}, alpha={coarse['asym']['alpha']:.2f}")

    if "fisher" not in coarse:
        print("[ERR] Fisher baseline must be enabled.", file=sys.stderr)
        sys.exit(1)
    fisher_tau_coarse = coarse["fisher"]["tau"]

    # Families to run in FINE
    selected_bias = rank_for_fine(coarse, fisher_tau_coarse)
    if not selected_bias:
        print("[INFO] No bias family met the coarse selection criterion; proceeding with Fisher only.")
    else:
        print(f"[INFO] Running FINE for families: {', '.join(selected_bias)} (plus Fisher)")

    # ===== FINE (full data) =====
    fine = {}
    Kf, Mf = build_fine_grids_from_winner("fisher", coarse["fisher"])
    fine["fisher"] = search_fisher(df, Kf, Mf)

    for fam in selected_bias:
        grids = build_fine_grids_from_winner(fam, coarse[fam])
        if fam == "linear":
            fine[fam] = search_linear(df, *grids)
        elif fam == "quadratic":
            fine[fam] = search_quadratic(df, *grids)
        elif fam == "sat":
            fine[fam] = search_saturating(df, *grids)
        elif fam == "satp":
            fine[fam] = search_power_saturating(df, *grids)
        elif fam == "asym":
            fine[fam] = search_asymmetric(df, *grids)
        else:
            raise ValueError(f"Unknown family in fine: {fam}")

    # ===== Full-data evaluation =====
    y  = df["score"].to_numpy(float)
    es = df["eval_sents"].to_numpy(float)
    cp = df["compound"].to_numpy(float)

    preds = {}
    for fam, params in fine.items():
        preds[fam] = family_predict(fam, params, cp, es)

    tau_f = kendall(preds["fisher"], y)
    if DO_BOOTSTRAP:
        ci_f = bootstrap_tau(preds["fisher"], y, B=B, conf=CONF, seed=SEED)
    print("\n=== Full-data FINE winners ===")
    print(f"Fisher        : τ={tau_f:.4f}" + (f"  {int(CONF*100)}% CI [{ci_f[0]:.4f}, {ci_f[1]:.4f}]" if DO_BOOTSTRAP else "")
          + f"  (k={fine['fisher']['k']}, m={fine['fisher']['m']})")

    for fam in selected_bias:
        yh = preds[fam]
        t  = kendall(yh, y)
        msg = f"{fam:<12}: τ={t:.4f}"
        if DO_BOOTSTRAP:
            lo, hi = bootstrap_tau(yh, y, B=B, conf=CONF, seed=SEED+hash(fam)%97)
            dmean, dlo, dhi, ppos = paired_bootstrap_delta_tau(yh, preds["fisher"], y, B=B, conf=CONF, seed=SEED+100+hash(fam)%97)
            msg += f"  {int(CONF*100)}% CI [{lo:.4f}, {hi:.4f}]  Δτ={dmean:+.4f} [{dlo:+.4f}, {dhi:+.4f}] P(Δ>0)={ppos:.3f}"
        params = fine[fam]
        if fam == "linear":
            msg += f"  (k={params['k']}, m={params['m']}, beta1={params['beta1']:+.3f})"
        elif fam == "quadratic":
            msg += f"  (k={params['k']}, m={params['m']}, beta1={params['beta1']:+.3f}, beta2={params['beta2']:+.3f})"
        elif fam == "sat":
            msg += f"  (k={params['k']}, m={params['m']}, beta={params['beta']:+.3f}, alpha={params['alpha']:.2f})"
        elif fam == "satp":
            msg += f"  (k={params['k']}, m={params['m']}, beta={params['beta']:+.3f}, alpha={params['alpha']:.2f}, p={params['p']:.2f})"
        elif fam == "asym":
            msg += f"  (k={params['k']}, m={params['m']}, beta_pos={params['beta_pos']:+.3f}, beta_neg={params['beta_neg']:+.3f}, alpha={params['alpha']:.2f})"
        print(msg)

    # ===== Random split: train coarse➜fine on train, evaluate on test =====
    if RUN_RANDOM_SPLIT:
        train, test = random_train_test_split(df, TEST_FRACTION, SEED)
        print(f"\n=== Random split (seed={SEED}, test_fraction={TEST_FRACTION:.2f}) ===")
        print(f"Train n={len(train)}, Test n={len(test)}")

        coarse_tr = {}
        coarse_tr["fisher"] = search_fisher(train, K_GRID_A, M_GRID_A)
        for fam in selected_bias:
            if fam == "linear":
                coarse_tr[fam] = search_linear(train, K_GRID_A, M_GRID_A, BETA1_LIN_A)
            elif fam == "quadratic":
                coarse_tr[fam] = search_quadratic(train, K_GRID_A, M_GRID_A, BETA1_QUAD_A, BETA2_QUAD_A)
            elif fam == "sat":
                coarse_tr[fam] = search_saturating(train, K_GRID_A, M_GRID_A, BETA_SAT_A, ALPHA_SAT_A)
            elif fam == "satp":
                coarse_tr[fam] = search_power_saturating(train, K_GRID_A, M_GRID_A, BETA_POW_A, ALPHA_POW_A, P_POW_A)
            elif fam == "asym":
                coarse_tr[fam] = search_asymmetric(train, K_GRID_A, M_GRID_A, BETA_POS_ASYM_A, BETA_NEG_ASYM_A, ALPHA_ASYM_A)

        fine_tr = {}
        Kb, Mb = build_fine_grids_from_winner("fisher", coarse_tr["fisher"])
        fine_tr["fisher"] = search_fisher(train, Kb, Mb)
        for fam in selected_bias:
            grids = build_fine_grids_from_winner(fam, coarse_tr[fam])
            if fam == "linear":
                fine_tr[fam] = search_linear(train, *grids)
            elif fam == "quadratic":
                fine_tr[fam] = search_quadratic(train, *grids)
            elif fam == "sat":
                fine_tr[fam] = search_saturating(train, *grids)
            elif fam == "satp":
                fine_tr[fam] = search_power_saturating(train, *grids)
            elif fam == "asym":
                fine_tr[fam] = search_asymmetric(train, *grids)

        # Evaluate on test
        y_te  = test["score"].to_numpy(float)
        es_te = test["eval_sents"].to_numpy(float)
        cp_te = test["compound"].to_numpy(float)
        yb_te = family_predict("fisher", fine_tr["fisher"], cp_te, es_te)
        tau_base_te = kendall(yb_te, y_te)
        print(f"Fisher  test τ = {tau_base_te:.4f}  (k={fine_tr['fisher']['k']}, m={fine_tr['fisher']['m']})")
        for fam in selected_bias:
            yh_te = family_predict(fam, fine_tr[fam], cp_te, es_te)
            print(f"{fam:<8} test τ = {kendall(yh_te, y_te):.4f}  (params={fine_tr[fam]})")

    # ===== Repeated k-fold CV among SELECTED families =====
    if RUN_CV:
        fams_for_cv = ["fisher"] + selected_bias
        print(f"\n=== Repeated k-fold CV — families: {', '.join(fams_for_cv)} ===")
        y_all  = df["score"].to_numpy(float)
        es_all = df["eval_sents"].to_numpy(float)
        cp_all = df["compound"].to_numpy(float)

        deltas = {fam: [] for fam in fams_for_cv if fam != "fisher"}
        taus_fam = {fam: [] for fam in fams_for_cv}
        taus_base = []

        for rep, tr_idx, va_idx in kfold_indices(len(df), CV_FOLDS, CV_REPEATS, SEED):
            dtr = df.iloc[tr_idx]; yv, esv, cpv = y_all[va_idx], es_all[va_idx], cp_all[va_idx]
            # Coarse on train
            coarse_fold = {}
            coarse_fold["fisher"] = search_fisher(dtr, K_GRID_A, M_GRID_A)
            if "linear" in selected_bias:
                coarse_fold["linear"] = search_linear(dtr, K_GRID_A, M_GRID_A, BETA1_LIN_A)
            if "quadratic" in selected_bias:
                coarse_fold["quadratic"] = search_quadratic(dtr, K_GRID_A, M_GRID_A, BETA1_QUAD_A, BETA2_QUAD_A)
            if "sat" in selected_bias:
                coarse_fold["sat"] = search_saturating(dtr, K_GRID_A, M_GRID_A, BETA_SAT_A, ALPHA_SAT_A)
            if "satp" in selected_bias:
                coarse_fold["satp"] = search_power_saturating(dtr, K_GRID_A, M_GRID_A, BETA_POW_A, ALPHA_POW_A, P_POW_A)
            if "asym" in selected_bias:
                coarse_fold["asym"] = search_asymmetric(dtr, K_GRID_A, M_GRID_A, BETA_POS_ASYM_A, BETA_NEG_ASYM_A, ALPHA_ASYM_A)
            # Fine grids around train coarse winners
            fine_fold = {}
            Kb, Mb = build_fine_grids_from_winner("fisher", coarse_fold["fisher"])
            fine_fold["fisher"] = search_fisher(dtr, Kb, Mb)
            for fam in selected_bias:
                grids = build_fine_grids_from_winner(fam, coarse_fold[fam])
                if fam == "linear":
                    fine_fold[fam] = search_linear(dtr, *grids)
                elif fam == "quadratic":
                    fine_fold[fam] = search_quadratic(dtr, *grids)
                elif fam == "sat":
                    fine_fold[fam] = search_saturating(dtr, *grids)
                elif fam == "satp":
                    fine_fold[fam] = search_power_saturating(dtr, *grids)
                elif fam == "asym":
                    fine_fold[fam] = search_asymmetric(dtr, *grids)

            # Validate on fold
            yb = family_predict("fisher", fine_fold["fisher"], cpv, esv)
            tb = kendall(yb, yv)
            taus_base.append(tb); taus_fam["fisher"].append(tb)
            for fam in selected_bias:
                yh = family_predict(fam, fine_fold[fam], cpv, esv)
                tf = kendall(yh, yv)
                deltas[fam].append(tf - tb)
                taus_fam[fam].append(tf)

        # Summarize CV
        summary = {}
        for fam in fams_for_cv:
            if fam == "fisher":
                summary[fam] = {"mean_tau": float(np.mean(taus_fam["fisher"]))}
                continue
            arr = np.array(deltas[fam], dtype=float)
            lo, hi = np.quantile(arr, [0.05, 0.95]) if arr.size else (np.nan, np.nan)
            ppos   = float(np.mean(arr > 0)) if arr.size else np.nan
            summary[fam] = {
                "mean_delta": float(np.mean(arr)) if arr.size else np.nan,
                "ci90": (float(lo), float(hi)),
                "p_pos": ppos,
                "mean_tau_family": float(np.mean(taus_fam[fam])) if taus_fam[fam] else np.nan,
                "mean_tau_base": float(np.mean(taus_fam["fisher"])) if taus_fam["fisher"] else np.nan,
                "n": int(arr.size)
            }

        print(f"folds={CV_FOLDS}, repeats={CV_REPEATS}")
        print(f"Fisher mean τ = {summary['fisher']['mean_tau']:.4f}")
        for fam in selected_bias:
            s = summary[fam]
            print(f"{fam:<8}: mean Δ={s['mean_delta']:+.4f}  90% CV [{s['ci90'][0]:+.4f}, {s['ci90'][1]:+.4f}]  "
                  f"P(Δ>0)={s['p_pos']:.3f}  mean τ fam/base={s['mean_tau_family']:.4f}/{s['mean_tau_base']:.4f}  n={s['n']}")

        # Final decision by CV rule
        elig = [(fam, summary[fam]) for fam in selected_bias if summary[fam]["ci90"][0] > 0]
        if elig:
            fam_best = max(elig, key=lambda kv: kv[1]["mean_delta"])[0]
        else:
            fam_best = "fisher"

        print("\n=== Final decision ===")
        if fam_best == "fisher":
            print("=> Choose Fisher (scale-only). CV does not show a robust lift for any selected bias.")
            bb = fine["fisher"]
            print(f"Deploy:\n  adjusted = tanh(atanh(c) * sigmoid({bb['k']:.3f}*(es-{bb['m']})))")
        else:
            print(f"=> Choose '{fam_best}' (CV Δτ lower bound > 0; best mean Δ among selected).")
            bp = fine[fam_best]
            if fam_best == "linear":
                print(f"Deploy:\n  adjusted = tanh(sigmoid({bp['k']:.3f}*(es-{bp['m']}))*atanh(c) + "
                      f"{bp['beta1']:+.3f}*((es-{bp['m']}) - (0 - {bp['m']})))")
            elif fam_best == "quadratic":
                print(f"Deploy:\n  adjusted = tanh(sigmoid({bp['k']:.3f}*(es-{bp['m']}))*atanh(c) + "
                      f"{bp['beta1']:+.3f}*((es-{bp['m']}) - (0 - {bp['m']})) + "
                      f"{bp['beta2']:+.3f}*(((es-{bp['m']})**2) - ((0 - {bp['m']})**2)))")
            elif fam_best == "sat":
                print(f"Deploy:\n  adjusted = tanh(sigmoid({bp['k']:.3f}*(es-{bp['m']}))*atanh(c) + "
                      f"{bp['beta']:+.3f}*(tanh({bp['alpha']:.2f}*(es-{bp['m']})) - tanh({bp['alpha']:.2f}*(0 - {bp['m']}))))")
            elif fam_best == "satp":
                print(f"Deploy:\n  adjusted = tanh(sigmoid({bp['k']:.3f}*(es-{bp['m']}))*atanh(c) + "
                      f"{bp['beta']:+.3f}*(tanh({bp['alpha']:.2f}*sign(es-{bp['m']})*abs(es-{bp['m']})**{bp['p']:.2f}) - "
                      f"tanh({bp['alpha']:.2f}*sign(0 - {bp['m']})*abs(0 - {bp['m']})**{bp['p']:.2f})))")
            elif fam_best == "asym":
                print(f"Deploy:\n  adjusted = tanh(sigmoid({bp['k']:.3f}*(es-{bp['m']}))*atanh(c) + "
                      f"(c>=0?{bp['beta_pos']:+.3f}:{bp['beta_neg']:+.3f})*(tanh({bp['alpha']:.2f}*(es-{bp['m']})) - tanh({bp['alpha']:.2f}*(0 - {bp['m']}))))")
    else:
        print("\n[INFO] CV disabled; consider enabling RUN_CV=True for a robust choice.")

if __name__ == "__main__":
    main()
