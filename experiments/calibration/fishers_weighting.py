"""Fisher-z weighting of the compound score by the number of evaluative sentences (was: fishers_weighting.py).

Status: experimental; source of the fixed Fisher step in CustomVADER.score_review (k, m, a).
Grid search with k-fold cross-validation and Fisher-weighted Kendall tau.  Run: python fishers_weighting.py --help
"""
# fit_fisher_tau.py
from __future__ import annotations
import sys, math, json, argparse
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
import re
from corpus_analysis import paths

# -------------------- Data loader -----------------------
TEXTS_DIR = Path(paths.GOLD_TEXTS_DIR)
CSV_PATH  = Path(paths.RA_SENTIMENT_CSV)
SCORE_RE = re.compile(r"^\s*Score:\s*([-+]?\d*\.?\d+)\s*$")

def reviewid_key(s: str) -> str:
    return str(s).split("::", 1)[0]

def filename_key(s: str) -> str:
    return s.split("__", 1)[0]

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
    if not TEXTS_DIR.is_dir():
        print(f"[ERR] missing dir {TEXTS_DIR}", file=sys.stderr); sys.exit(1)
    if not CSV_PATH.is_file():
        print(f"[ERR] missing csv {CSV_PATH}", file=sys.stderr); sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    need = {"review_id", "compound", "eval_sents"}
    if not need.issubset(df.columns):
        print(f"[ERR] CSV must contain {need}", file=sys.stderr); sys.exit(1)

    df["key"] = df["review_id"].astype(str).apply(reviewid_key)
    df["compound"] = pd.to_numeric(df["compound"], errors="coerce").clip(-1, 1)
    df["eval_sents"] = pd.to_numeric(df["eval_sents"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["compound"])
    df_csv = df.drop_duplicates("key", keep="first")[["key","compound","eval_sents"]]

    rows, miss_score, miss_match = [], 0, 0
    for p in sorted(TEXTS_DIR.glob("*.txt")):
        s = (read_score(p) / 5.0) - 1.0
        if s is None:
            miss_score += 1; continue
        key = filename_key(p.name)
        m = df_csv[df_csv["key"] == key]
        if m.empty:
            miss_match += 1; continue
        rows.append({
            "key": key,
            "filename": p.name,
            "score": float(s),
            "compound": float(m["compound"].iloc[0]),
            "eval_sents": int(m["eval_sents"].iloc[0]),
        })
    if miss_score or miss_match:
        print(f"[INFO] skipped {miss_score} no/invalid score; {miss_match} no CSV match.", file=sys.stderr)
    out = pd.DataFrame(rows)
    if out.empty:
        print("[ERR] no matched rows", file=sys.stderr); sys.exit(2)
    return out
# --------------------------------------------------------


# ==================== Fisher weighting transform ====================
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def fisher_weight_transform_from_z(z: np.ndarray, eval_sents: np.ndarray,
                                   k: float, m: float, a: float = 1.0) -> np.ndarray:
    """
    u = tanh( z * (a * σ(k*(eval_sents - m))) ), where z = atanh(compound_clipped)
    """
    w = _sigmoid(k * (np.asarray(eval_sents, float) - m))
    return np.tanh(z * (a * w))

def fisher_weight_transform(compound: np.ndarray, eval_sents: np.ndarray,
                            k: float, m: float, a: float = 1.0) -> np.ndarray:
    c = np.asarray(compound, float).clip(-0.999999, 0.999999)
    z = np.arctanh(c)
    return fisher_weight_transform_from_z(z, eval_sents, k, m, a)

# ============================ K-fold & helpers ================================
def kfold_indices(n: int, k: int, seed: int) -> List[Tuple[np.ndarray,np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i]) if k>1 else folds[i]
        out.append((train, val))
    return out

def _make_pair_indices(n: int, n_pairs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, n, size=n_pairs)
    i2 = rng.integers(0, n, size=n_pairs)
    return i1, i2

def pairwise_dmse_magnitude(y: np.ndarray, u: np.ndarray, n_pairs: int = 50000,
                            k: Optional[float] = None,
                            i1: Optional[np.ndarray] = None,
                            i2: Optional[np.ndarray] = None) -> Tuple[float, float]:
    n = len(y)
    if n < 2: return float("nan"), float("nan")
    if i1 is None or i2 is None:
        i1, i2 = _make_pair_indices(n, n_pairs, seed=123)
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
    return {"pearson_abs": float(r_abs), "spearman_abs": float(rho_abs),
            "spread_ratio_abs": float(spread_ratio_abs), "cmse_center": float(cmse_center)}

def kendall_tau_safe(y: np.ndarray, u: np.ndarray) -> float:
    if y.size < 2: return float("nan")
    tau, _ = kendalltau(y, u)
    return float(tau) if tau is not None else float("nan")

def rmse(y: np.ndarray, u: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - u)**2))) if y.size else float("nan")

def mae(y: np.ndarray, u: np.ndarray) -> float:
    return float(np.mean(np.abs(y - u))) if y.size else float("nan")

def balanced_sign_recall(y: np.ndarray, u: np.ndarray, eps: float = 0.1) -> float:
    sy = np.sign(y)
    su = np.sign(u)
    pos_mask = sy > 0
    neg_mask = sy < 0
    pos_rec = (np.sum(su[pos_mask] > 0) + eps) / (np.sum(pos_mask) + eps)
    neg_rec = (np.sum(su[neg_mask] < 0) + eps) / (np.sum(neg_mask) + eps)
    return float(0.5 * (pos_rec + neg_rec))

def fisher_weighted_tau(tau_list: List[float], fold_ns: List[int]) -> float:
    taus = np.asarray(tau_list, dtype=float)
    ns   = np.asarray(fold_ns, dtype=float)
    mask = np.isfinite(taus) & (ns > 0)
    if not np.any(mask): return float("nan")
    rhos = np.sin(0.5*np.pi*taus[mask])               # τ -> ρ
    zs   = np.arctanh(np.clip(rhos, -0.999999, 0.999999))
    w    = ns[mask] / ns[mask].sum()
    zbar = np.sum(w * zs)
    rho  = np.tanh(zbar)
    tau  = (2.0/np.pi) * np.arcsin(np.clip(rho, -1.0, 1.0))  # ρ -> τ
    return float(tau)

# ============================ Evaluation loop =================================
def evaluate_fisher(y: np.ndarray, s: np.ndarray, es: np.ndarray,
                    kfold: int, seed: int, dmse_pairs: int,
                    # penalties
                    w_rmse: float, w_mae: float, w_sign_miss: float, w_log_k: float, w_spread: float,
                    # z-post-scale grid
                    a_min: float, a_max: float, a_steps: int
                    ):
    """
    Returns a function that evaluates (k,m) with per-fold TRAIN-tuned z-post-scale 'a',
    applies that 'a' to the fold's validation, aggregates metrics, and returns selection_score
    plus CV-median/mean of the chosen 'a' values.
    """
    a_vals = np.linspace(a_min, a_max, max(1, int(a_steps)))
    splits = kfold_indices(y.size, kfold, seed)
    # Deterministic per-fold pair indices
    fold_pairs = []
    for fold_id, (tr, va) in enumerate(splits):
        i1_tr, i2_tr = _make_pair_indices(len(tr), dmse_pairs, seed=seed*100003 + 17*fold_id + 1)
        i1_va, i2_va = _make_pair_indices(len(va), dmse_pairs, seed=seed*100003 + 17*fold_id + 2)
        fold_pairs.append((i1_tr, i2_tr, i1_va, i2_va))

    # Precompute z once per fold (atanh of clipped s)
    zs = np.arctanh(np.clip(s.astype(float), -0.999999, 0.999999))

    def _eval_for_params(k: float, m: float) -> Dict[str, float]:
        taus, rmses, maes, sign_recalls, logk2s, logspread2s = [], [], [], [], [], []
        agg = {"dmse_mag": [], "k_pair": [],
               "pearson_abs": [], "spearman_abs": [], "spread_ratio_abs": [], "cmse_center": []}
        fold_ns = []
        a_folds: List[float] = []

        for (tr, va), (i1_tr, i2_tr, i1_va, i2_va) in zip(splits, fold_pairs):
            z_tr = zs[tr]; z_va = zs[va]
            es_tr = es[tr]; es_va = es[va]

            # Precompute base weights per fold (independent of 'a')
            w_tr = _sigmoid(k * (es_tr - m))
            w_va = _sigmoid(k * (es_va - m))

            # Choose best 'a' on TRAIN (minimising selection objective on TRAIN)
            best_a, best_sel = 1.0, float("inf")
            for a in a_vals:
                u_tr_a = np.tanh(z_tr * (a * w_tr))
                dmse_tr, k_tr = pairwise_dmse_magnitude(y[tr], u_tr_a, n_pairs=dmse_pairs, i1=i1_tr, i2=i2_tr)
                mags_tr = magnitude_metrics(y[tr], u_tr_a, k_for_spread=k_tr)
                tau_tr  = kendall_tau_safe(y[tr], u_tr_a)
                R_tr, A_tr = rmse(y[tr], u_tr_a), mae(y[tr], u_tr_a)
                SR_tr = balanced_sign_recall(y[tr], u_tr_a, A_tr/2.0)
                sign_miss_tr = max(0.0, 1.0 - SR_tr)
                sel_tr = (
                    - tau_tr
                    + w_rmse*R_tr + w_mae*A_tr + w_sign_miss*sign_miss_tr
                    + w_log_k*(math.log(max(k_tr,1e-12))**2)
                    + w_spread*(math.log(max(mags_tr["spread_ratio_abs"],1e-12))**2)
                )
                if sel_tr < best_sel:
                    best_sel, best_a = sel_tr, float(a)
            a_folds.append(best_a)

            # Apply best 'a' to VALIDATION
            u_va = np.tanh(z_va * (best_a * w_va))

            dmse_va, k_train = pairwise_dmse_magnitude(y[va], u_va, n_pairs=dmse_pairs, i1=i1_va, i2=i2_va)
            # For spread penalty, use same k as above style (estimate on VAL directly from u_va,y_va)
            _, k_va = pairwise_dmse_magnitude(y[va], u_va, n_pairs=dmse_pairs, i1=i1_va, i2=i2_va)
            mags = magnitude_metrics(y[va], u_va, k_for_spread=k_va)
            
            taus.append(kendall_tau_safe(y[va], u_va))
            rmses.append(rmse(y[va], u_va))
            ma = mae(y[va], u_va)
            maes.append(ma)
            SR = balanced_sign_recall(y[va], u_va, eps=ma / 2.0)
            sign_recalls.append(SR)

            logk2      = (math.log(max(k_va, 1e-12)) ** 2) if np.isfinite(k_va) and k_va>0 else 10.0
            spread_val = mags.get("spread_ratio_abs", np.nan)
            logspread2 = (math.log(max(spread_val, 1e-12)) ** 2) if np.isfinite(spread_val) and spread_val>0 else 10.0
            logk2s.append(logk2); logspread2s.append(logspread2)
            fold_ns.append(len(va))

            agg["dmse_mag"].append(dmse_va)
            agg["k_pair"].append(k_va)
            for mkey in ["pearson_abs","spearman_abs","spread_ratio_abs","cmse_center"]:
                agg[mkey].append(float(mags[mkey]))

        tau_fisher = fisher_weighted_tau(taus, fold_ns)
        out = {k: float(np.nanmean(v)) for k, v in agg.items()}
        out["kendall_tau_fisher"] = float(tau_fisher)
        out["rmse"] = float(np.nanmean(rmses))
        out["mae"]  = float(np.nanmean(maes))
        out["sign_recall_bal"] = float(np.nanmean(sign_recalls))
        out["pen_log_k2"] = float(np.nanmean(logk2s))
        out["pen_log_spread2"] = float(np.nanmean(logspread2s))

        sign_miss = max(0.0, 1.0 - out["sign_recall_bal"])
        sel = (
            - out["kendall_tau_fisher"]
            + w_rmse * out["rmse"]
            + w_mae  * out["mae"]
            + w_sign_miss * sign_miss
            + w_log_k    * out["pen_log_k2"]
            + w_spread   * out["pen_log_spread2"]
        )
        out["selection_score"] = float(sel)
        out["a_cv_median"] = float(np.median(a_folds))
        out["a_cv_mean"]   = float(np.mean(a_folds))
        return out

    return _eval_for_params

# ================================== Main =====================================
def main():
    ap = argparse.ArgumentParser(description="Optimise Fisher-weight u = tanh(atanh(c) * (a * σ(k*(eval_sents - m)))) for Kendall’s τ with soft guardrails and z-post-scale.")
    # Data & CV
    ap.add_argument("--kfold", type=int, default=16)
    ap.add_argument("--seed", type=int, default=8898)
    ap.add_argument("--dmse_pairs", type=int, default=120000)

    # Grid for (k, m)
    ap.add_argument("--kmin", type=float, default=0.20)
    ap.add_argument("--kmax", type=float, default=0.40)
    ap.add_argument("--ksteps", type=int, default=11, help="number of steps inclusive between kmin..kmax")
    ap.add_argument(
        "--mgrid",
        type=str,
        default="12,12.25,12.5,12.75,13,13.25,13.5,13.75,14",
        help="comma-separated m values"
    )

    # z-post-scale grid (a >= 1 recommended)
    ap.add_argument("--post_scale_z_min", type=float, default=1.9)
    ap.add_argument("--post_scale_z_max", type=float, default=2.9)
    ap.add_argument("--post_scale_z_steps", type=int, default=21)

    # Penalties (generous defaults)
    ap.add_argument("--w_rmse", type=float, default=0.075)
    ap.add_argument("--w_mae", type=float, default=0.075)
    ap.add_argument("--w_sign_miss", type=float, default=0.0)
    ap.add_argument("--w_log_k", type=float, default=0.075)
    ap.add_argument("--w_spread", type=float, default=0.150)

    # Output
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--export", type=str, default="", help="Optional JSON export of the chosen parameters and metrics")

    args = ap.parse_args()

    df = load_joined()
    y  = df["score"].to_numpy(float)      # scaled to [-1,1] by loader
    s  = df["compound"].to_numpy(float)   # VADER [-1,1]
    es = df["eval_sents"].to_numpy(int)   # sentence counts

    evaluator_factory = evaluate_fisher(
        y, s, es,
        kfold=args.kfold, seed=args.seed, dmse_pairs=args.dmse_pairs,
        w_rmse=args.w_rmse, w_mae=args.w_mae, w_sign_miss=args.w_sign_miss,
        w_log_k=args.w_log_k, w_spread=args.w_spread,
        a_min=args.post_scale_z_min, a_max=args.post_scale_z_max, a_steps=args.post_scale_z_steps
    )

    # Build search grid
    ks = np.linspace(args.kmin, args.kmax, max(2, args.ksteps))
    ms = [float(x) for x in args.mgrid.split(",") if x.strip() != ""]
    rows = []

    print(f"[INFO] evaluating Fisher-weight grid |k|={len(ks)} × |m|={len(ms)} with {args.kfold}-fold CV...", file=sys.stderr)
    best = None
    best_score = float("inf")

    for k in ks:
        for m in ms:
            metrics = evaluator_factory(k=float(k), m=float(m))
            row = {"family": "fisher_weight", "p_k": float(k), "p_m": float(m), **metrics}
            rows.append(row)
            sel = metrics["selection_score"]
            if np.isfinite(sel) and sel < best_score:
                best_score = sel
                best = (k, m, metrics)

    leaderboard = pd.DataFrame(rows).sort_values("selection_score", ascending=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)

    # Baseline identity (reference only)
    u_id = s
    tau_id = kendall_tau_safe(y, u_id)
    dmse_id, kpair_id = pairwise_dmse_magnitude(y, u_id, n_pairs=args.dmse_pairs)
    mags_id = magnitude_metrics(y, u_id, k_for_spread=kpair_id)
    base_row = {
        "family": "identity",
        "p_k": np.nan, "p_m": np.nan,
        "kendall_tau_fisher": tau_id,  # not cross-validated, just reference
        "rmse": rmse(y, u_id),
        "mae": mae(y, u_id),
        "sign_recall_bal": balanced_sign_recall(y, u_id),
        "dmse_mag": dmse_id,
        "k_pair": kpair_id,
        **mags_id,
        "pen_log_k2": (math.log(max(kpair_id,1e-12))**2) if kpair_id>0 else np.nan,
        "pen_log_spread2": (math.log(max(mags_id["spread_ratio_abs"],1e-12))**2) if np.isfinite(mags_id["spread_ratio_abs"]) and mags_id["spread_ratio_abs"]>0 else np.nan,
        "selection_score": np.nan,
    }

    print("\n=== Baseline (identity, reference only) ===")
    print(pd.DataFrame([base_row]).to_string(index=False))

    print(f"\n=== Leaderboard (top {args.topn} by selection_score; lower is better) ===")
    print(leaderboard.head(args.topn).to_string(index=False))

    print("\n--- Top 5 by Fisher-weighted Kendall’s τ (higher is better) ---")
    print(leaderboard.sort_values("kendall_tau_fisher", ascending=False).head(5).to_string(index=False))

    if best is None:
        print("[ERR] No valid Fisher candidate found.", file=sys.stderr); sys.exit(3)

    best_k, best_m, best_cv = best
    a_cv = float(best_cv.get("a_cv_median", 1.0))

    # --------- Refit best on full data and (optionally) re-scan 'a' on full data ----------
    z_full = np.arctanh(np.clip(s.astype(float), -0.999999, 0.999999))
    # Use CV-median a by default
    u_full = fisher_weight_transform_from_z(z_full, es, best_k, best_m, a=a_cv)

    # Also compute full-data optimal 'a' over the same grid (diagnostic)
    a_vals_full = np.linspace(args.post_scale_z_min, args.post_scale_z_max, max(1, int(args.post_scale_z_steps)))
    best_a_full, best_sel_full = a_cv, float("inf")
    for a in a_vals_full:
        u_a = fisher_weight_transform_from_z(z_full, es, best_k, best_m, a=a)
        # Full-data selection objective (diagnostic only)
        dmse_fd, k_fd = pairwise_dmse_magnitude(y, u_a, n_pairs=args.dmse_pairs)
        mags_fd = magnitude_metrics(y, u_a, k_for_spread=k_fd)
        tau_fd = kendall_tau_safe(y, u_a)
        R_fd, A_fd = rmse(y, u_a), mae(y, u_a)
        SR_fd = balanced_sign_recall(y, u_a)
        sign_miss_fd = max(0.0, 1.0 - SR_fd)
        sel_fd = (-tau_fd + args.w_rmse*R_fd + args.w_mae*A_fd + args.w_sign_miss*sign_miss_fd
                  + args.w_log_k*(math.log(max(k_fd,1e-12))**2)
                  + args.w_spread*(math.log(max(mags_fd["spread_ratio_abs"],1e-12))**2))
        if sel_fd < best_sel_full:
            best_sel_full, best_a_full = float(sel_fd), float(a)

    # Final metrics using CV-a
    tau_full = kendall_tau_safe(y, u_full)
    dmse_full, k_pair_full = pairwise_dmse_magnitude(y, u_full, n_pairs=args.dmse_pairs)
    mags_full = magnitude_metrics(y, u_full, k_for_spread=k_pair_full)

    print("\n=== Best Fisher-weight transform (refit on full data) ===")
    print(" Transform family : fisher_weight + z-post-scale")
    print(" Params           : " + f"k={best_k:g}, m={best_m:g}, a_cv={a_cv:g}  (a_full_opt={best_a_full:g})")
    t_desc = f"t(s) = tanh(atanh(s) * (a * σ({best_k:g}*(eval_sents-{best_m:g}))))"
    print(f" Equation (deploy): u = {t_desc}  with a={a_cv:g}")
    print(" Note             : u stays in [-1, 1] and preserves sign.")

    print("\n--- Full-data metrics (using a_cv) ---")
    print(f" kendall_tau      = {tau_full:.6f}   (primary objective)")
    print(f" rmse             = {rmse(y, u_full):.6f}")
    print(f" mae              = {mae(y, u_full):.6f}")
    print(f" sign_recall_bal  = {balanced_sign_recall(y, u_full):.6f}")
    print(f" dmse_mag         = {dmse_full:.6f}")
    print(f" cmse_center      = {mags_full['cmse_center']:.6f}")
    print(f" pearson_abs      = {mags_full['pearson_abs']:.6f}")
    print(f" spearman_abs     = {mags_full['spearman_abs']:.6f}")
    print(f" spread_ratio_abs = {mags_full['spread_ratio_abs']:.6f}   # uses k_pair")
    print(f" k_pair           = {k_pair_full:.6f}")
    print(f" pen_log_k2       = {(math.log(max(k_pair_full,1e-12))**2):.6f}")
    sr_full = mags_full['spread_ratio_abs']
    pen_sp = (math.log(max(sr_full,1e-12))**2) if np.isfinite(sr_full) and sr_full>0 else float('nan')
    print(f" pen_log_spread2  = {pen_sp:.6f}")

    if args.export:
        payload = {
            "family": "fisher_weight",
            "params": {"k": float(best_k), "m": float(best_m), "a_cv": float(a_cv), "a_full_opt": float(best_a_full)},
            "transform_desc": t_desc + f", a={a_cv:g}",
            "metrics_cv": best_cv,
            "metrics_full": {
                "kendall_tau": tau_full,
                "rmse": rmse(y, u_full),
                "mae": mae(y, u_full),
                "sign_recall_bal": balanced_sign_recall(y, u_full),
                "dmse_mag": dmse_full,
                "cmse_center": mags_full["cmse_center"],
                "pearson_abs": mags_full["pearson_abs"],
                "spearman_abs": mags_full["spearman_abs"],
                "spread_ratio_abs": mags_full["spread_ratio_abs"],
                "k_pair": k_pair_full,
                "pen_log_k2": (math.log(max(k_pair_full,1e-12))**2),
                "pen_log_spread2": pen_sp,
            },
            "note": "Deploy by computing u = tanh(atanh(s) * (a * σ(k*(eval_sents-m)))). Output u ∈ [-1,1], sign-preserving.",
        }
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[OK] wrote best transform to {args.export}")

    print("\nOne-liner (NumPy) for deployment (using a_cv):")
    print(f"u = np.tanh(np.arctanh(np.clip(s, -0.999999, 0.999999)) * ({a_cv:g}*(1/(1+np.exp(-({best_k:g}*(eval_sents-{best_m:g}))))) ))")

if __name__ == "__main__":
    main()
