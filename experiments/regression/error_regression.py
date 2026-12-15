"""Error regression: ten warp families with an affine fit (was: error_regression.py).

Status: alternative approach. Signed power, tanh, atanh, rational-quadratic, arcsin, signed exponential, three
piecewise forms and power+atanh; stratified folds; predictive and magnitude metrics.
Run: python error_regression.py --help
"""
from __future__ import annotations
import sys, json, argparse, math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
import re
from corpus_analysis import paths

# -------------------- Data loader (compounds already pre-corrected) -----------
TEXTS_DIR = Path(paths.GOLD_TEXTS_DIR)
CSV_PATH  = Path(paths.RA_SENTIMENT_CSV)
SCORE_RE = re.compile(r"^\s*Score:\s*([-+]?\d*\.?\d+)\s*$")

def reviewid_key(s: str) -> str: return str(s).split("::", 1)[0]
def filename_key(s: str) -> str: return s.split("__", 1)[0]

def read_score(p: Path) -> float | None:
    try:
        with p.open("r", encoding="utf-8") as f:
            line = f.readline().strip()
    except Exception as e:
        print(f"[WARN] read fail {p}: {e}", file=sys.stderr); return None
    m = SCORE_RE.match(line or "")
    if not m:
        print(f"[WARN] no 'Score:' in {p.name}", file=sys.stderr); return None
    try:
        return float(m.group(1))
    except Exception:
        print(f"[WARN] bad score in {p.name}: {m.group(1)!r}", file=sys.stderr); return None

def load_joined() -> pd.DataFrame:
    if not TEXTS_DIR.is_dir(): print(f"[ERR] missing dir {TEXTS_DIR}", file=sys.stderr); sys.exit(1)
    if not CSV_PATH.is_file(): print(f"[ERR] missing csv {CSV_PATH}", file=sys.stderr); sys.exit(1)
    df = pd.read_csv(CSV_PATH)
    need = {"review_id","compound"}
    if not need.issubset(df.columns):
        print(f"[ERR] CSV must contain {need}", file=sys.stderr); sys.exit(1)

    # IMPORTANT: 'compound' is assumed ALREADY Fisher/magnitude-corrected upstream and in [-1,1].
    df["key"] = df["review_id"].astype(str).apply(reviewid_key)
    df["compound"] = pd.to_numeric(df["compound"], errors="coerce").clip(-1, 1)
    df = df.dropna(subset=["compound"])
    df_csv = df.drop_duplicates("key", keep="first")[ ["key","compound"] ]

    rows, miss_score, miss_match = [], 0, 0
    for p in sorted(TEXTS_DIR.glob("*.txt")):
        s = (read_score(p) / 5.0) - 1.0  # scale human 0..10 → [-1,1]
        if s is None: miss_score += 1; continue
        key = filename_key(p.name)
        m = df_csv[df_csv["key"] == key]
        if m.empty: miss_match += 1; continue
        rows.append({"key": key, "filename": p.name, "score": float(s), "compound": float(m["compound"].iloc[0])})
    if miss_score or miss_match:
        print(f"[INFO] skipped {miss_score} no/invalid score; {miss_match} no CSV match.", file=sys.stderr)
    out = pd.DataFrame(rows)
    if out.empty: print("[ERR] no matched rows", file=sys.stderr); sys.exit(2)
    return out

# ==================== Bounded, odd, monotone warps ([-1,1]→[-1,1]) ============
@dataclass(frozen=True)
class Candidate:
    family: str
    params: Dict[str, float]
    transform: Callable[[np.ndarray], np.ndarray]  # vectorized, outputs in [-1,1]

def signed_power(s: np.ndarray, p: float) -> np.ndarray:
    return np.sign(s) * (np.abs(s) ** float(p))

def tanh_warp(s: np.ndarray, k: float) -> np.ndarray:
    k = float(k)
    return np.tanh(k*s) / (np.tanh(k) if k != 0 else 1.0)

def atanh_norm(s: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(alpha)
    x = np.clip(alpha * s, -0.999999999, 0.999999999)
    top = np.arctanh(x)
    denom = np.arctanh(np.clip(alpha, 0, 0.999999999))
    denom = denom if denom > 0 else 1.0
    return top / denom

def rational_quad_norm(s: np.ndarray, g: float) -> np.ndarray:
    g = float(g)
    denom = 1.0 - g*(s**2)
    denom = np.clip(denom, 1e-12, None)
    raw = s / denom
    scale = 1.0 / (1.0 - g) if (1.0 - g) != 0 else 1.0
    return raw / scale

def arcsin_norm(s: np.ndarray, beta: float) -> np.ndarray:
    beta = float(beta)
    x = np.clip(beta * s, -0.999999999, 0.999999999)
    top = np.arcsin(x)
    denom = np.arcsin(np.clip(beta, 0, 0.999999999))
    denom = denom if denom > 0 else 1.0
    return top / denom

def signed_exp(s: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(s)
    num = np.expm1(k*a)
    den = np.expm1(k) if k != 0 else 1.0
    return np.sign(s) * (num / (den if den != 0 else 1.0))

def piecewise_hinge_norm(s: np.ndarray, c: float, m_edge: float) -> np.ndarray:
    a = np.abs(s)
    inner = a <= c
    out = np.empty_like(a)
    out[inner]  = a[inner]
    out[~inner] = c + m_edge*(a[~inner] - c)
    max1 = c + m_edge*(1 - c)
    max1 = max(max1, 1e-12)
    out = np.clip(out / max1, 0, 1)
    return np.sign(s) * out

def piecewise_center_boost_norm(s: np.ndarray, c: float, m_center: float, m_edge: float) -> np.ndarray:
    a = np.abs(s)
    inner = a <= c
    out = np.empty_like(a)
    out[inner]  = m_center * a[inner]
    out[~inner] = m_center*c + m_edge*(a[~inner] - c)
    max1 = m_center*c + m_edge*(1 - c)
    max1 = max(max1, 1e-12)
    out = np.clip(out / max1, 0, 1)
    return np.sign(s) * out

def piecewise_tail_boost_asym_norm(u: np.ndarray, c_tail: float, m_mid: float,
                                   m_tail_pos: float, m_tail_neg: float) -> np.ndarray:
    """
    Apply AFTER a symmetric warp (e.g., piecewise_center_boost_norm).
    Corrects positive/negative tails separately while keeping the mid-band shared.

    u ∈ [-1,1] -> [-1,1], odd-ish with per-sign normalization (g(±1)=±1).
    - c_tail: breakpoint in |u| where tail slope starts (e.g. 0.90–0.94)
    - m_mid:  slope for |u| <= c_tail (keep around 1.0 to preserve mid)
    - m_tail_pos: slope for positive tail
    - m_tail_neg: slope for negative tail
    """
    sgn = np.sign(u)
    a   = np.abs(u)

    # Sign-specific tail slope
    mt = np.where(u >= 0.0, float(m_tail_pos), float(m_tail_neg))

    # Piecewise numerator (magnitude)
    c_tail = float(c_tail); m_mid = float(m_mid)
    num_inner = m_mid * a
    num_outer = m_mid * c_tail + mt * (a - c_tail)
    num = np.where(a <= c_tail, num_inner, num_outer)

    # Per-sign normalization so outputs stay within [-1,1] and end at ±1
    den_pos = max(m_mid * c_tail + float(m_tail_pos) * (1.0 - c_tail), 1e-12)
    den_neg = max(m_mid * c_tail + float(m_tail_neg) * (1.0 - c_tail), 1e-12)
    den = np.where(u >= 0.0, den_pos, den_neg)

    out = np.clip(num / den, 0.0, 1.0)
    return sgn * out

def signed_power_atanh_norm(s: np.ndarray, p: float, alpha: float) -> np.ndarray:
    return atanh_norm(signed_power(s, p), alpha)

# ============================ CV splits & predictive metrics ===================
def kfold_indices(n: int, k: int, seed: int) -> List[Tuple[np.ndarray,np.ndarray]]:
    rng = np.random.default_rng(seed); idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i]) if k>1 else folds[i]
        out.append((train, val))
    return out

def kfold_indices_stratified_by_abs_s(s: np.ndarray, k: int, seed: int, n_bins: int = 10):
    rng = np.random.default_rng(seed)
    a = np.abs(s)
    bins = np.quantile(a, np.linspace(0, 1, n_bins+1))
    bins[0] -= 1e-12; bins[-1] += 1e-12
    bucket_idx = np.digitize(a, bins[1:-1], right=False)
    per_bucket = [[] for _ in range(n_bins)]
    for i, b in enumerate(bucket_idx): per_bucket[b].append(i)
    # split each bucket, then interleave
    folds = [ [] for _ in range(k) ]
    for bucket in per_bucket:
        bucket = np.array(bucket)
        rng.shuffle(bucket)
        parts = np.array_split(bucket, k)
        for j in range(k): folds[j].extend(parts[j].tolist())
    out = []
    all_idx = set(range(len(s)))
    for j in range(k):
        val = np.array(folds[j], dtype=int)
        train = np.array(sorted(all_idx - set(val.tolist())), dtype=int)
        out.append((train, val))
    return out

def fit_affine_nonneg(u: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mu_u = float(np.mean(u)); mu_y = float(np.mean(y))
    var_u = float(np.mean((u - mu_u)**2))
    if var_u <= 0: return 0.0, mu_y
    cov_uy = float(np.mean((u - mu_u)*(y - mu_y)))
    a_hat = cov_uy / var_u
    if not np.isfinite(a_hat) or a_hat < 0.0: return 0.0, mu_y
    b_hat = mu_y - a_hat*mu_u
    return float(a_hat), float(b_hat)

def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0: return float("nan")
    return float(pearsonr(x, y)[0])

def _lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx2, sy2 = float(np.var(x)), float(np.var(y))
    r = _safe_corr(x, y)
    if not np.isfinite(r): return float("nan")
    denom = sx2 + sy2 + (mx - my)**2
    return float(2 * r * (sx2**0.5) * (sy2**0.5) / denom) if denom > 0 else float("nan")

def _explained_variance(y: np.ndarray, yhat: np.ndarray) -> float:
    vy = float(np.var(y))
    if vy == 0: return float("nan")
    return float(1.0 - np.var(y - yhat) / vy)

def _calibration(y: np.ndarray, yhat: np.ndarray) -> Tuple[float, float]:
    my, mx = float(np.mean(y)), float(np.mean(yhat))
    vx = float(np.mean((yhat - mx)**2))
    if vx <= 0: return float("nan"), float(my)
    cov = float(np.mean((yhat - mx)*(y - my)))
    slope = cov / vx
    intercept = my - slope * mx
    return float(slope), float(intercept)

def metrics_predictive(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y = y_true; yp = y_pred
    err = y - yp
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(err**2)))
    mae  = float(np.mean(np.abs(err)))
    medae = float(np.median(np.abs(err)))
    maxae = float(np.max(np.abs(err))) if err.size else float("nan")
    me   = float(np.mean(err))
    mede = float(np.median(err))
    q10, q90 = float(np.quantile(err, 0.10)), float(np.quantile(err, 0.90))
    p005 = float(np.mean(np.abs(err) <= 0.05))
    p010 = float(np.mean(np.abs(err) <= 0.10))
    p020 = float(np.mean(np.abs(err) <= 0.20))
    r = _safe_corr(y, yp)
    try: srho = float(spearmanr(y, yp)[0]) if y.size >= 3 else float("nan")
    except Exception: srho = float("nan")
    try: ktau = float(kendalltau(y, yp)[0]) if y.size >= 3 else float("nan")
    except Exception: ktau = float("nan")
    ccc = _lin_ccc(y, yp)
    evs = _explained_variance(y, yp)
    slope, intercept = _calibration(y, yp)
    vy = float(np.var(y)); vyp = float(np.var(yp))
    var_ratio = float(vyp / vy) if vy > 0 else float("nan")
    sign_agree = float(np.mean(np.sign(y) == np.sign(yp))) if y.size else float("nan")

    return {
        "R2": r2, "RMSE": rmse, "MAE": mae, "MedAE": medae, "MaxAE": maxae,
        "ME": me, "MedE": mede, "ErrQ10": q10, "ErrQ90": q90,
        "Pct|E|<=0.05": p005, "Pct|E|<=0.10": p010, "Pct|E|<=0.20": p020,
        "Pearson": r, "Spearman": srho, "Kendall": ktau, "CCC": ccc, "ExplVar": evs,
        "CalSlope": slope, "CalIntercept": intercept, "VarRatio": var_ratio, "SignAgree": sign_agree
    }

# ============================ Magnitude diagnostics ============================
def _make_pair_indices(n: int, n_pairs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, n, size=n_pairs)
    i2 = rng.integers(0, n, size=n_pairs)
    return i1, i2

def pairwise_dmse_magnitude(y: np.ndarray, u: np.ndarray, n_pairs: int,
                            i1: Optional[np.ndarray] = None, i2: Optional[np.ndarray] = None,
                            k: Optional[float] = None) -> Tuple[float, float]:
    """
    Magnitude Δ-loss on pairs. dy=|yi-yj|, du=|ui-uj|.
    If k is None, fit nonnegative k on these pairs; return (dmse, k).
    """
    n = len(y)
    if n < 2: return float("nan"), float("nan")
    if i1 is None or i2 is None:
        i1, i2 = _make_pair_indices(n, n_pairs, seed=12345)
    dy = np.abs(y[i1] - y[i2]); du = np.abs(u[i1] - u[i2])
    if k is None:
        denom = (du**2).mean()
        k = ((du * dy).mean() / max(denom, 1e-12))
        k = max(0.0, float(k))
    dmse = float(((dy - k*du)**2).mean())
    return dmse, float(k)

def magnitude_metrics(y: np.ndarray, u: np.ndarray, k_for_spread: Optional[float] = None) -> Dict[str, float]:
    yc = y - np.mean(y); uc = u - np.mean(u)
    ay, au = np.abs(yc), np.abs(uc)
    r_abs = pearsonr(ay, au)[0] if y.size >= 3 else np.nan
    rho_abs = spearmanr(ay, au)[0] if y.size >= 3 else np.nan
    sy, su = float(np.std(ay, ddof=0)), float(np.std(au, ddof=0))
    k = 1.0 if (k_for_spread is None or not np.isfinite(k_for_spread)) else float(k_for_spread)
    spread_ratio_abs = (k*su / sy) if sy > 0 else np.nan
    cmse_center = float(np.mean((ay - k*au)**2))
    return {
        "pearson_abs": float(r_abs),
        "spearman_abs": float(rho_abs),
        "spread_ratio_abs": float(spread_ratio_abs),
        "cmse_center": float(cmse_center)
    }

# ============================ Candidate grid ==================================
def build_grid(dense_power: bool, widen: bool) -> List[Candidate]:
    cands: List[Candidate] = []
    # Identity
    cands.append(Candidate("identity", {}, lambda s: np.clip(s, -1, 1)))

    # Inclusive helpers (avoid endpoint misses)
    def ar1(start, stop, step=0.1):  return np.round(np.arange(start, stop + step/2, step), 1).astype(float)
    def ar2(start, stop, step=0.01): return np.round(np.arange(start, stop + step/2, step), 2).astype(float)
    def ar3(start, stop, step=0.001):return np.round(np.arange(start, stop + step/2, step), 3).astype(float)

    # -------- Symmetric pcb --------
    for c in ar2(0.64, 0.78, 0.01):         # was 0.64–0.78 @ 0.01
        for mc in ar2(0.50, 0.62, 0.01):     # was 0.52–0.62 @ 0.01
            for me in ar2(0.94, 1.08, 0.01):  # was 0.92–1.05 @ 0.01
                cands.append(Candidate(
                    "piecewise_center_boost_norm",
                    {"c": float(c), "m_center": float(mc), "m_edge": float(me)},
                    lambda s, c=c, mc=mc, me=me: piecewise_center_boost_norm(s, c, mc, me)
                ))

    # -------- pcb → sign-aware tail --------
    #for c in [0.71]:            # broaden knee search
    #    for mc in [0.57]:       # coarser mid slope
    #        for me in [0.985]:  # wider edge slope
    #            for ct in ar3(0.50, 0.90, 0.10):               # shared tail breakpoint
    #                for mm in ar3(0.95, 1.05, 0.025):           # fix mid slope to preserve bulk
    #                    for mtp in ar3(0.60, 1.40, 0.10):      # + tail slope
    #                        for mtn in ar3(0.60, 1.40, 0.10):  # - tail slope (slightly heavier)
    #                            cands.append(Candidate(
    #                                "pcb_then_asym_tail_norm",
    #                                {
    #                                    "c": float(c), "m_center": float(mc), "m_edge": float(me),
    #                                    "c_tail": float(ct), "m_mid": float(mm),
    #                                    "m_tail_pos": float(mtp), "m_tail_neg": float(mtn)
    #                                },
    #                                lambda s, c=c, mc=mc, me=me, ct=ct, mm=mm, mtp=mtp, mtn=mtn:
    #                                    piecewise_tail_boost_asym_norm(
    #                                        piecewise_center_boost_norm(s, c, mc, me),
    #                                        ct, mm, mtp, mtn
    #                                    )
    #                            ))
    return cands

# ================================ Main ========================================
def main():
    ap = argparse.ArgumentParser(
        description="Stage 2: Best bounded monotone warp + affine (a>=0) by a composite objective "
                    "[RMSE/MAE + penalties for spread_ratio_abs and k_pair]. R² is reported only."
    )
    ap.add_argument("--kfold", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dense_power", action="store_true", help="Denser grid for signed power near 0.30–0.36.")
    ap.add_argument("--widen_alternates", action="store_true", help="Widen grids for alternate warp families.")
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--export", type=str, default="", help="Optional JSON export of best model.")
    # magnitude diagnostics control
    ap.add_argument("--dmse_pairs", type=int, default=150000, help="Pairs per fold for dmse_mag.")
    ap.add_argument("--mag_seed", type=int, default=777, help="Seed for magnitude pair sampling.")
    # spread constraints (hard guard + soft penalty)
    ap.add_argument("--spread_min", type=float, default=None, help="Hard lower bound on spread_ratio_abs (CV mean).")
    ap.add_argument("--spread_max", type=float, default=None, help="Hard upper bound on spread_ratio_abs (CV mean).")
    ap.add_argument("--spread_target", type=float, default=0.80, help="Target spread ratio for soft penalty.")
    ap.add_argument("--spread_lambda", type=float, default=0.05, help="λ weight for squared log spread deviation.")
    ap.add_argument("--tailgap_lambda", type=float, default=0.0,
                    help="Weight for | |ErrQ10| - ErrQ90 | in objective (CV mean).")
    # k_pair constraints (hard guard + soft penalty)
    ap.add_argument("--kpair_min", type=float, default=None, help="Hard lower bound on k_pair (CV mean).")
    ap.add_argument("--kpair_max", type=float, default=None, help="Hard upper bound on k_pair (CV mean).")
    ap.add_argument("--kpair_target", type=float, default=0.80, help="Target k_pair for soft penalty.")
    ap.add_argument("--kpair_lambda", type=float, default=0.05, help="λ weight for squared log k_pair deviation.")
    # objective weights
    ap.add_argument("--w_rmse", type=float, default=1.0, help="Weight for RMSE in the objective.")
    ap.add_argument("--w_mae",  type=float, default=0.5, help="Weight for MAE in the objective.")
    ap.add_argument("--w_dmse", type=float, default=0.0, help="Optional weight for dmse_mag in the objective.")
    ap.add_argument("--w_cmse", type=float, default=0.0, help="Optional weight for cmse_center in the objective.")
    ap.add_argument("--corr_bonus", type=float, default=0.0, help="Subtract corr_bonus*Pearson from objective (tie-break).")
    # optional OOF dump
    ap.add_argument("--dump_cv_preds", type=str, default="", help="If set, write a CSV of CV predictions for the best model.")
    args = ap.parse_args()

    df = load_joined()
    y = df["score"].to_numpy(dtype=float)      # human (scaled [-1,1])
    s = df["compound"].to_numpy(dtype=float)   # pre-corrected doc compounds in [-1,1]

    candidates = build_grid(dense_power=args.dense_power, widen=args.widen_alternates)
    print(f"[INFO] evaluating {len(candidates)} monotone warps with {args.kfold}-fold CV...", file=sys.stderr)

    splits = kfold_indices_stratified_by_abs_s(s, args.kfold, args.seed)

    # Precompute deterministic pair indices per fold for magnitude metrics (train/val)
    fold_pairs = []
    for fold_id, (tr, va) in enumerate(splits):
        i1_tr, i2_tr = _make_pair_indices(len(tr), args.dmse_pairs, seed=args.mag_seed*100003 + 17*fold_id + 1)
        i1_va, i2_va = _make_pair_indices(len(va), args.dmse_pairs, seed=args.mag_seed*100003 + 17*fold_id + 2)
        fold_pairs.append((i1_tr, i2_tr, i1_va, i2_va))

    rows = []
    best_row: Dict[str, float] | None = None

    def _penalty_log_sq(x: float, target: float, lam: float) -> float:
        if not (np.isfinite(x) and x > 0 and target and target > 0):
            return 1e6  # large penalty for invalid values
        return lam * (math.log(x / target) ** 2)

    def obj_value(row: Dict[str, float]) -> float:
        # Soft penalties on spread and k_pair deviations (log-scale squared distance)
        pen_spread = _penalty_log_sq(row.get("spread_ratio_abs", np.nan), args.spread_target, args.spread_lambda)
        pen_kpair  = _penalty_log_sq(row.get("k_pair", np.nan), args.kpair_target, args.kpair_lambda)
        obj = (
            args.w_rmse * row.get("RMSE", np.inf) +
            args.w_mae  * row.get("MAE",  np.inf) +
            args.w_dmse * row.get("dmse_mag", 0.0) +
            args.w_cmse * row.get("cmse_center", 0.0) +
            pen_spread + pen_kpair -
            args.corr_bonus * (row.get("Pearson", 0.0) if np.isfinite(row.get("Pearson", np.nan)) else 0.0)
        )
        row["_pen_spread"] = pen_spread
        row["_pen_kpair"]  = pen_kpair
        tail_gap = abs(abs(row.get("ErrQ10", np.nan)) - row.get("ErrQ90", np.nan))
        if np.isfinite(tail_gap):
            obj += args.tailgap_lambda * tail_gap
        row["_Obj"] = obj
        return obj

    def passes_hard(row: Dict[str, float]) -> bool:
        """Return True iff row passes spread/k_pair hard guardrails. Treat NaN as failure."""
        sr = row.get("spread_ratio_abs", np.nan)
        kp = row.get("k_pair", np.nan)

        def ge(x, t):  # x >= t (with None tolerant)
            return (t is None) or (np.isfinite(x) and x >= t)

        def le(x, t):  # x <= t (with None tolerant)
            return (t is None) or (np.isfinite(x) and x <= t)

        return ge(sr, args.spread_min) and le(sr, args.spread_max) and \
               ge(kp, args.kpair_min)  and le(kp, args.kpair_max)

    # --------------------------- Evaluate candidates ---------------------------
    for cand in candidates:
        fold_pred_metrics = []
        fold_mag_dmse = []
        fold_mag_k = []
        fold_mag_cmse = []
        fold_mag_pearson_abs = []
        fold_mag_spearman_abs = []
        fold_mag_spread = []
        a_list, b_list = [], []

        try:
            for (tr, va), (i1_tr, i2_tr, i1_va, i2_va) in zip(splits, fold_pairs):
                # transform
                u_tr = np.clip(cand.transform(s[tr]), -1, 1)
                u_va = np.clip(cand.transform(s[va]), -1, 1)

                # affine fit on TRAIN
                a, b = fit_affine_nonneg(u_tr, y[tr])
                a_list.append(a)
                b_list.append(b)

                # predictions on VAL
                yhat = a * u_va + b
                fold_pred_metrics.append(metrics_predictive(y[va], yhat))

                # magnitude diagnostics: fit k on TRAIN pairs, score on VAL with that k
                dmse_tr, k_train = pairwise_dmse_magnitude(y[tr], u_tr, n_pairs=args.dmse_pairs, i1=i1_tr, i2=i2_tr)
                dmse_va, _ = pairwise_dmse_magnitude(y[va], u_va, n_pairs=args.dmse_pairs, i1=i1_va, i2=i2_va, k=k_train)
                mags = magnitude_metrics(y[va], u_va, k_for_spread=k_train)

                fold_mag_dmse.append(dmse_va)
                fold_mag_k.append(k_train)
                fold_mag_cmse.append(mags["cmse_center"])
                fold_mag_pearson_abs.append(mags["pearson_abs"])
                fold_mag_spearman_abs.append(mags["spearman_abs"])
                fold_mag_spread.append(mags["spread_ratio_abs"])
        except Exception as e:
            print(f"[WARN] candidate failed ({cand.family} {cand.params}): {e}", file=sys.stderr)
            continue

        # CV means (predictive)
        pred_keys = ["R2", "RMSE", "MAE", "MedAE", "MaxAE", "ME", "MedE", "ErrQ10", "ErrQ90",
                     "Pct|E|<=0.05", "Pct|E|<=0.10", "Pct|E|<=0.20",
                     "Pearson", "Spearman", "Kendall", "CCC", "ExplVar",
                     "CalSlope", "CalIntercept", "VarRatio", "SignAgree"]
        pred_avg = {k: float(np.nanmean([m[k] for m in fold_pred_metrics])) for k in pred_keys}

        # CV means (magnitude)
        mag_avg = {
            "dmse_mag": float(np.nanmean(fold_mag_dmse)),
            "k_pair": float(np.nanmean(fold_mag_k)),
            "cmse_center": float(np.nanmean(fold_mag_cmse)),
            "pearson_abs": float(np.nanmean(fold_mag_pearson_abs)),
            "spearman_abs": float(np.nanmean(fold_mag_spearman_abs)),
            "spread_ratio_abs": float(np.nanmean(fold_mag_spread)),
        }

        row = {
            "family": cand.family,
            **{f"p_{k}": v for k, v in cand.params.items()},
            **pred_avg,
            **mag_avg,
            "a_cv_mean": float(np.mean(a_list)),
            "a_cv_std":  float(np.std(a_list)),
            "b_cv_mean": float(np.mean(b_list)),
            "b_cv_std":  float(np.std(b_list)),
        }

        # compute objective & penalties
        _ = obj_value(row)

        # Always keep rows so we can optionally show a raw leaderboard
        rows.append(row)

        # Hard guardrails only gate eligibility for best_row (provisional)
        if not passes_hard(row):
            continue

        if best_row is None or row["_Obj"] < best_row["_Obj"]:
            best_row = row

    if not rows:
        print("[ERR] No valid candidate evaluated.", file=sys.stderr)
        sys.exit(3)

    # --------------------------- Build leaderboards ----------------------------
    leaderboard = pd.DataFrame(rows)

    # Sort by objective; tie-breakers: RMSE, MAE, -Pearson
    leaderboard = leaderboard.sort_values(
        ["_Obj", "RMSE", "MAE", "Pearson"],
        ascending=[True, True, True, False]
    )

    # Hard-filtered view using the same guard logic
    def _mask_fn(r):
        return passes_hard(r.to_dict())

    hard_mask = leaderboard.apply(_mask_fn, axis=1)
    leaderboard_hard = leaderboard[hard_mask].sort_values(
        ["_Obj", "RMSE", "MAE", "Pearson"],
        ascending=[True, True, True, False]
    )

    # Baseline identity (raw)
    base = leaderboard[leaderboard["family"] == "identity"].head(1)
    if not base.empty:
        print("\n=== Baseline (identity warp + affine) ===")
        print(base.to_string(index=False))

    # Print both views for clarity
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", None)

    print(f"\n=== Leaderboard (RAW; top {args.topn} by Objective→RMSE→MAE→Pearson) ===")
    print(leaderboard.head(args.topn).to_string(index=False))

    if leaderboard_hard.empty:
        print("\n=== Leaderboard (HARD-FILTERED) ===")
        print("(no rows pass hard guardrails)")
        print("[ERR] No candidate passes hard guardrails. "
              "Tip: relax --kpair_min/--spread_min or widen search grids.", file=sys.stderr)
        sys.exit(3)
    else:
        print(f"\n=== Leaderboard (HARD-FILTERED; top {args.topn}) ===")
        print(leaderboard_hard.head(args.topn).to_string(index=False))

    # --------------------------- Choose best & report --------------------------
    if best_row is None:
        # Shouldn't happen because we exit earlier if leaderboard_hard is empty,
        # but keep a defensive check.
        print("[ERR] Unexpected: no best_row after hard filtering.", file=sys.stderr)
        sys.exit(4)

    # Show the chosen best (by objective) with penalties
    print("\n=== Selected best candidate (by Objective within hard guards) ===")
    show_cols = [
        "family", "_Obj", "R2", "RMSE", "MAE", "Pearson",
        "dmse_mag", "cmse_center", "k_pair", "spread_ratio_abs",
        "_pen_spread", "_pen_kpair", "a_cv_mean", "a_cv_std", "b_cv_mean", "b_cv_std"
    ] + [c for c in best_row.keys() if c.startswith("p_")]
    # Keep only existing keys (defense)
    show_cols = [c for c in show_cols if c in best_row]
    print(pd.DataFrame([best_row])[show_cols].to_string(index=False))

    # ------------------ Optional: write OOF preds for best model ---------------
    if args.dump_cv_preds:
        fam = best_row["family"]
        params = {k[2:]: v for k, v in best_row.items() if k.startswith("p_") and pd.notnull(v)}

        def make_t_from_best(fam, params):
            if fam == "identity": return lambda x: np.clip(x, -1, 1)
            if fam == "signed_power": return lambda x, p=float(params["p"]): signed_power(x, p)
            if fam == "tanh_warp": return lambda x, k=float(params["k"]): tanh_warp(x, k)
            if fam == "atanh_norm": return lambda x, a=float(params["alpha"]): atanh_norm(x, a)
            if fam == "rational_quad_norm": return lambda x, g=float(params["g"]): rational_quad_norm(x, g)
            if fam == "arcsin_norm": return lambda x, b=float(params["beta"]): arcsin_norm(x, b)
            if fam == "signed_exp": return lambda x, k=float(params["k"]): signed_exp(x, k)
            if fam == "piecewise_hinge_norm":
                c = float(params["c"]); me = float(params["m_edge"])
                return lambda x: piecewise_hinge_norm(x, c, me)
            if fam == "piecewise_center_boost_norm":
                c = float(params["c"]); mc = float(params["m_center"]); me = float(params["m_edge"])
                return lambda x: piecewise_center_boost_norm(x, c, mc, me)
            if fam == "pcb_then_asym_tail_norm":
                c  = float(params["c"]);  mc  = float(params["m_center"]); me  = float(params["m_edge"])
                ct = float(params["c_tail"]); mm  = float(params["m_mid"])
                mtp= float(params["m_tail_pos"]); mtn = float(params["m_tail_neg"])
                return lambda x: piecewise_tail_boost_asym_norm(
                    piecewise_center_boost_norm(x, c, mc, me),
                    ct, mm, mtp, mtn
                )
            if fam == "signed_power_atanh_norm":
                p = float(params["p"]); a = float(params["alpha"])
                return lambda x: signed_power_atanh_norm(x, p, a)
            raise RuntimeError(f"unknown family {fam}")

        tbest = make_t_from_best(fam, params)

        n = y.size
        yhat_oof = np.empty(n, dtype=float); yhat_oof[:] = np.nan
        for (tr, va) in splits:
            u_tr = np.clip(tbest(s[tr]), -1, 1)
            a, b = fit_affine_nonneg(u_tr, y[tr])
            yhat_oof[va] = a * np.clip(tbest(s[va]), -1, 1) + b

        oof = pd.DataFrame({
            "key": df["key"].to_numpy(),
            "y_true": y,
            "yhat_oof": yhat_oof,
            "residual": y - yhat_oof,
            "compound": s
        })
        oof.to_csv(args.dump_cv_preds, index=False)
        print(f"[OK] wrote CV predictions to {args.dump_cv_preds}")

    # ------------------ Refit best on FULL data and rich metrics ---------------
    fam = best_row["family"]
    params = {k[2:]: v for k, v in best_row.items() if k.startswith("p_") and pd.notnull(v)}

    def make_t(fam, params):
        if fam == "identity":
            return (lambda ss: np.clip(ss, -1, 1)), "t(s) = s"

        if fam == "signed_power":
            return (lambda ss, p=params["p"]: signed_power(ss, p)), f"t(s) = sign(s)*|s|^{params['p']:g}"

        if fam == "tanh_warp":
            k = params["k"]
            return (lambda ss, k=k: tanh_warp(ss, k)), f"t(s) = tanh({k:g}*s)/tanh({k:g})"

        if fam == "atanh_norm":
            a = params["alpha"]
            return (lambda ss, a=a: atanh_norm(ss, a)), f"t(s) = atanh(clip({a:g}*s))/atanh({a:g})"

        if fam == "rational_quad_norm":
            g = params["g"]
            return (lambda ss, g=g: rational_quad_norm(ss, g)), f"t(s) = (s/(1-{g:g}s^2))*(1-{g:g})"

        if fam == "arcsin_norm":
            b = params["beta"]
            return (lambda ss, b=b: arcsin_norm(ss, b)), f"t(s) = arcsin(clip({b:g}*s))/arcsin({b:g})"

        if fam == "signed_exp":
            k = params["k"]
            return (lambda ss, k=k: signed_exp(ss, k)), f"t(s) = sign(s)*(expm1({k:g}|s|)/expm1({k:g}))"

        if fam == "piecewise_hinge_norm":
            c = params["c"]; me = params["m_edge"]
            return (lambda ss, c=c, me=me: piecewise_hinge_norm(ss, c, me)), f"t(s) = hinge_norm(c={c:g}, m_edge={me:g})"

        if fam == "piecewise_center_boost_norm":
            c = params["c"]; mc = params["m_center"]; me = params["m_edge"]
            return (lambda ss, c=c, mc=mc, me=me: piecewise_center_boost_norm(ss, c, mc, me)), \
                   f"t(s) = center_boost_norm(c={c:g}, m_center={mc:g}, m_edge={me:g})"

        if fam == "pcb_then_asym_tail_norm":
            c = params["c"]; mc = params["m_center"]; me = params["m_edge"]
            ct = params["c_tail"]; mm = params["m_mid"]
            mtp = params["m_tail_pos"]; mtn = params["m_tail_neg"]
            return (
                lambda ss, c=c, mc=mc, me=me, ct=ct, mm=mm, mtp=mtp, mtn=mtn:
                    piecewise_tail_boost_asym_norm(
                        piecewise_center_boost_norm(ss, c, mc, me),
                        ct, mm, mtp, mtn
                    ),
                f"t(s) = pcb(c={c:g}, mc={mc:g}, me={me:g}) → tail_asym(c_tail={ct:g}, m_mid={mm:g}, "
                f"m_tail_pos={mtp:g}, m_tail_neg={mtn:g})"
            )

        if fam == "signed_power_atanh_norm":
            p = params["p"]; a = params["alpha"]
            return (lambda ss, p=p, a=a: signed_power_atanh_norm(ss, p, a)), \
                   f"t(s) = atanh({a:g}*sign(s)*|s|^{p:g})/atanh({a:g})"

        raise RuntimeError(f"Unknown family {fam}")

    t_func, t_desc = make_t(fam, params)
    u_full = np.clip(t_func(s), -1, 1)
    a_full, b_full = fit_affine_nonneg(u_full, y)
    yhat_full = a_full*u_full + b_full
    mets_full = metrics_predictive(y, yhat_full)

    # Full-data magnitude metrics (estimate k on full, score on full with same k)
    i1_full, i2_full = _make_pair_indices(len(y), args.dmse_pairs, seed=args.mag_seed*100003 + 99991)
    dmse_full, k_pair_full = pairwise_dmse_magnitude(y, u_full, n_pairs=args.dmse_pairs, i1=i1_full, i2=i2_full, k=None)
    mags_full = magnitude_metrics(y, u_full, k_for_spread=k_pair_full)

    print("\n=== Best monotone warp + affine (refit on full data) ===")
    print(f" Transform family : {fam}")
    print(" Params           : " + (", ".join(f"{k}={v:g}" for k,v in params.items()) if params else "(none)"))
    print(f" Warp equation    : u = t(s)  with  {t_desc}")
    print(f" Affine fit       : ŷ = a * u + b   with   a = {a_full:.6f} (>=0),   b = {b_full:.6f}")

    print("\n--- Full-data predictive metrics (rich) ---")
    key_order = ["R2","ExplVar","RMSE","MAE","MedAE","MaxAE","ME","MedE","ErrQ10","ErrQ90",
                 "Pct|E|<=0.05","Pct|E|<=0.10","Pct|E|<=0.20",
                 "Pearson","Spearman","Kendall","CCC",
                 "CalSlope","CalIntercept","VarRatio","SignAgree"]
    for k in key_order:
        v = mets_full.get(k, np.nan)
        print(f" {k:13s}: {v:.6f}" if isinstance(v, (int,float)) else f" {k:13s}: {v}")

    print("\n--- Full-data magnitude diagnostics ---")
    print(f" dmse_mag         : {dmse_full:.6f}   (lower is better)")
    print(f" cmse_center      : {mags_full['cmse_center']:.6f}")
    print(f" pearson_abs      : {mags_full['pearson_abs']:.6f}")
    print(f" spearman_abs     : {mags_full['spearman_abs']:.6f}")
    print(f" spread_ratio_abs : {mags_full['spread_ratio_abs']:.6f}")
    print(f" k_pair (|Δu|→|Δy|): {k_pair_full:.6f}")

    # ------------------------------- Export -----------------------------------
    if args.export:
        payload = {
            "family": fam,
            "params": {k: (float(v) if v is not None else None) for k,v in params.items()},
            "transform_desc": t_desc,
            "affine": {"a": float(a_full), "b": float(b_full), "constraint": "a>=0"},
            "objective": {
                "value": float(best_row["_Obj"]),
                "penalties": {"spread_logsq": float(best_row["_pen_spread"]), "kpair_logsq": float(best_row["_pen_kpair"])},
                "weights": {
                    "w_rmse": args.w_rmse, "w_mae": args.w_mae, "w_dmse": args.w_dmse, "w_cmse": args.w_cmse,
                    "spread_target": args.spread_target, "spread_lambda": args.spread_lambda,
                    "kpair_target": args.kpair_target, "kpair_lambda": args.kpair_lambda,
                    "corr_bonus": args.corr_bonus
                }
            },
            "metrics_full": {k: (float(mets_full[k]) if k in mets_full and np.isfinite(mets_full[k]) else None) for k in key_order},
            "magnitude_full": {
                "dmse_mag": float(dmse_full),
                "cmse_center": float(mags_full["cmse_center"]),
                "pearson_abs": float(mags_full["pearson_abs"]),
                "spearman_abs": float(mags_full["spearman_abs"]),
                "spread_ratio_abs": float(mags_full["spread_ratio_abs"]),
                "k_pair": float(k_pair_full)
            },
            "cv_summary": {
                "a_cv_mean": float(best_row["a_cv_mean"]), "a_cv_std": float(best_row["a_cv_std"]),
                "b_cv_mean": float(best_row["b_cv_mean"]), "b_cv_std": float(best_row["b_cv_std"]),
                "cv_metrics_mean": {
                    k: (float(best_row[k]) if k in best_row and pd.notnull(best_row[k]) else None)
                    for k in (["R2","RMSE","MAE","Pearson","Spearman","Kendall","CCC","ExplVar",
                               "CalSlope","CalIntercept","VarRatio","SignAgree",
                               "Pct|E|<=0.05","Pct|E|<=0.10","Pct|E|<=0.20","MedAE","MaxAE","ME","MedE","ErrQ10","ErrQ90"])
                },
                "cv_magnitude_mean": {
                    "dmse_mag": float(best_row["dmse_mag"]),
                    "cmse_center": float(best_row["cmse_center"]),
                    "pearson_abs": float(best_row["pearson_abs"]),
                    "spearman_abs": float(best_row["spearman_abs"]),
                    "spread_ratio_abs": float(best_row["spread_ratio_abs"]),
                    "k_pair": float(best_row["k_pair"])
                }
            },
            "note": "Deploy: u = t(s) ∈ [-1,1] (sign-preserving), then ŷ = a*u + b to predict human score (scaled [-1,1])."
        }
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[OK] wrote best model to {args.export}")

    # ----------------------- Deployment one-liner ------------------------------
    print("\nOne-liner (Python) for deployment:")
    if fam == "identity":
        print(f"u = s; yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "signed_power":
        print(f"u = np.sign(s)*(np.abs(s)**{params['p']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "tanh_warp":
        print(f"u = np.tanh({params['k']:g}*s)/np.tanh({params['k']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "atanh_norm":
        print(f"u = np.arctanh(np.clip({params['alpha']:g}*s,-0.999999999,0.999999999))/np.arctanh({params['alpha']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "rational_quad_norm":
        print(f"u = (s/(1-{params['g']:g}*s**2))*(1-{params['g']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "arcsin_norm":
        print(f"u = np.arcsin(np.clip({params['beta']:g}*s,-0.999999999,0.999999999))/np.arcsin({params['beta']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "signed_exp":
        print(f"u = np.sign(s)*(np.expm1({params['k']:g}*np.abs(s))/np.expm1({params['k']:g})); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "piecewise_hinge_norm":
        print("# def phi(a,c,me): return np.where(a<=c, a, c+me*(a-c)) / (c+me*(1-c))")
        print(f"u = np.sign(s)*phi(np.abs(s), c={params['c']:g}, me={params['m_edge']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "piecewise_center_boost_norm":
        print("# def pcb(a,c,mc,me): out=np.where(a<=c, mc*a, mc*c+me*(a-c)); return out/(mc*c+me*(1-c))")
        print(f"u = np.sign(s)*pcb(np.abs(s), c={params['c']:g}, mc={params['m_center']:g}, me={params['m_edge']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "signed_power_atanh_norm":
        print(f"u = np.arctanh(np.clip({params['alpha']:g}*np.sign(s)*(np.abs(s)**{params['p']:g}),-0.999999999,0.999999999))/np.arctanh({params['alpha']:g}); yhat = {a_full:.10g}*u + {b_full:.10g}")
    elif fam == "pcb_then_asym_tail_norm":
        print("# def pcb(a,c,mc,me): out=np.where(a<=c, mc*a, mc*c+me*(a-c)); return out/(mc*c+me*(1-c))")
        print("# def tail_asym(a,ct,mm,mtp,mtn,sgn):")
        print("#     num = np.where(a<=ct, mm*a, mm*ct + (mtp if sgn>=0 else mtn)*(a-ct))")
        print("#     den = (mm*ct + (mtp if sgn>=0 else mtn)*(1-ct)); return num/np.maximum(den,1e-12)")
        print(f"u1 = np.sign(s)*pcb(np.abs(s), c={params['c']:g}, mc={params['m_center']:g}, me={params['m_edge']:g})")
        print("sgn = np.sign(u1); a = np.abs(u1)")
        print(f"den_pos = {params['m_mid']:g}*{params['c_tail']:g} + {params['m_tail_pos']:g}*(1-{params['c_tail']:g})")
        print(f"den_neg = {params['m_mid']:g}*{params['c_tail']:g} + {params['m_tail_neg']:g}*(1-{params['c_tail']:g})")
        print(f"num = np.where(a<={params['c_tail']:g}, {params['m_mid']:g}*a, "
              f"{params['m_mid']:g}*{params['c_tail']:g} + np.where(sgn>=0,{params['m_tail_pos']:g},{params['m_tail_neg']:g})*(a-{params['c_tail']:g}))")
        print("den = np.where(sgn>=0, den_pos, den_neg)")
        print("u  = sgn * np.clip(num/np.maximum(den,1e-12), 0, 1)")
        print(f"yhat = {a_full:.10g}*u + {b_full:.10g}")

if __name__ == "__main__":
    main()
