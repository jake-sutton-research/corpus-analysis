"""Magnitude correction: signed power, z-space gain and convex blend (was: magnitude_regression.py).

Status: experimental; source of the fixed magnitude step in CustomVADER.score_review (p, a, beta).
Run: python magnitude_regression.py --help
"""
# fit_signed_power_mag_zgain.py
from __future__ import annotations
import sys, math, json, argparse, re
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
from corpus_analysis import paths

# -------------------- IO --------------------
TEXTS_DIR = Path(paths.GOLD_TEXTS_DIR)
CSV_PATH  = Path(paths.RA_SENTIMENT_CSV)
SCORE_RE  = re.compile(r"^\s*Score:\s*([-+]?\d*\.?\d+)\s*$")

def reviewid_key(s: str) -> str: return str(s).split("::", 1)[0]
def filename_key(s: str) -> str:  return s.split("__", 1)[0]

def read_score(p: Path) -> Optional[float]:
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
    if not CSV_PATH.is_file():  print(f"[ERR] missing csv {CSV_PATH}", file=sys.stderr); sys.exit(1)
    df = pd.read_csv(CSV_PATH)
    need = {"review_id","compound"}  # `compound` already includes Fisher's weighting in your pipeline
    if not need.issubset(df.columns):
        print(f"[ERR] CSV must contain {need}", file=sys.stderr); sys.exit(1)

    df["key"] = df["review_id"].astype(str).apply(reviewid_key)
    df["compound"] = pd.to_numeric(df["compound"], errors="coerce").clip(-1, 1)
    df = df.dropna(subset=["compound"])
    df_csv = df.drop_duplicates("key", keep="first")[["key","compound"]]

    rows, miss_score, miss_match = [], 0, 0
    for p in sorted(TEXTS_DIR.glob("*.txt")):
        s = read_score(p)
        if s is None: miss_score += 1; continue
        score = (s / 5.0) - 1.0  # map [0,5] -> [-1,1]
        key = filename_key(p.name)
        m = df_csv[df_csv["key"] == key]
        if m.empty: miss_match += 1; continue
        rows.append({
            "key": key,
            "filename": p.name,
            "score": float(score),
            "compound": float(m["compound"].iloc[0]),
        })
    if miss_score or miss_match:
        print(f"[INFO] skipped {miss_score} no/invalid score; {miss_match} no CSV match.", file=sys.stderr)
    out = pd.DataFrame(rows)
    if out.empty: print("[ERR] no matched rows", file=sys.stderr); sys.exit(2)
    return out

# --------------- Transforms ----------------
def signed_power(u0: np.ndarray, p: float) -> np.ndarray:
    """Odd, monotone, bounded on [-1,1]."""
    a = np.abs(u0)
    return np.sign(u0) * (a ** float(p))

def z_gain(u: np.ndarray, a: float) -> np.ndarray:
    """Monotone z-space gain: tanh(a * atanh(u))."""
    x = np.clip(u, -0.999999, 0.999999)
    return np.tanh(float(a) * np.arctanh(x))

def power_then_zgain(u0: np.ndarray, p: float, a: float) -> np.ndarray:
    u_pow = signed_power(u0, p)
    if not np.isfinite(a) or abs(a - 1.0) < 1e-12:
        return u_pow
    return z_gain(u_pow, a)

def convex_blend(u_trans: np.ndarray, u0: np.ndarray, beta: float) -> np.ndarray:
    """
    Convex identity blend: u = (1 - beta) * u_trans + beta * u0
    For beta in [0,1], result stays in [-1,1] since it's a convex combination.
    """
    b = float(beta)
    if b <= 0.0: return u_trans
    if b >= 1.0: return u0
    return np.clip((1.0 - b) * u_trans + b * u0, -1.0, 1.0)

# --------------- CV helpers / metrics ---------------
def kfold_indices(n: int, k: int, seed: int) -> List[Tuple[np.ndarray,np.ndarray]]:
    rng = np.random.default_rng(seed); idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        va = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i]) if k>1 else folds[i]
        out.append((tr, va))
    return out

def _make_pair_indices(n: int, n_pairs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=n_pairs), rng.integers(0, n, size=n_pairs)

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

def pearson_safe(y: np.ndarray, u: np.ndarray) -> float:
    if y.size < 2: return float("nan")
    try:
        r, _ = pearsonr(y, u)
        return float(r)
    except Exception:
        return float("nan")

def rmse(y: np.ndarray, u: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - u)**2))) if y.size else float("nan")

def mae(y: np.ndarray, u: np.ndarray) -> float:
    return float(np.mean(np.abs(y - u))) if y.size else float("nan")

def balanced_sign_recall(y: np.ndarray, u: np.ndarray) -> float:
    sy = np.sign(y); su = np.sign(u)
    pos_mask = sy > 0; neg_mask = sy < 0
    pos_rec = np.mean((su[pos_mask] > 0)) if np.any(pos_mask) else 1.0
    neg_rec = np.mean((su[neg_mask] < 0)) if np.any(neg_mask) else 1.0
    return float(0.5*(pos_rec + neg_rec))

# --------------- Evaluator ---------------
def evaluate_power_z_grid(y: np.ndarray, u0: np.ndarray,
                          kfold: int, seed: int, dmse_pairs: int,
                          p_vals: np.ndarray,
                          a_vals: np.ndarray,
                          b_vals: np.ndarray,
                          w_dmse: float, w_cmse: float, w_spread: float,
                          w_pearson: float, w_rmse: float, w_sign_miss: float,
                          w_k: float):
    """
    MINIMISE selection_score:
      w_dmse*dmse_mag + w_cmse*cmse_center + w_spread*(log spread)^2
      + w_pearson*(1 - Pearson r) + w_rmse*RMSE + w_sign_miss*(1 - sign_recall)
      + w_k*(log k_pair)^2
    Kendall's tau is monotone-invariant; reported only.
    """
    splits = kfold_indices(y.size, kfold, seed)
    fold_pairs = []
    for fid, (tr, va) in enumerate(splits):
        fold_pairs.append((
            *_make_pair_indices(len(tr), dmse_pairs, seed=seed*100003 + 17*fid + 1),
            *_make_pair_indices(len(va), dmse_pairs, seed=seed*100003 + 17*fid + 2),
        ))

    def eval_pab(p: float, a: float, beta: float) -> Dict[str, float]:
        taus, rhos, rmses, maes, srec, logk2s, logsp2s = [], [], [], [], [], [], []
        agg = {"dmse_mag": [], "k_pair": [], "pearson_abs": [], "spearman_abs": [], "spread_ratio_abs": [], "cmse_center": []}
        for (tr, va), (i1_tr, i2_tr, i1_va, i2_va) in zip(splits, fold_pairs):
            # Transform -> optional blend with identity
            u_tr = power_then_zgain(u0[tr], p, a)
            u_va = power_then_zgain(u0[va], p, a)
            u_tr = convex_blend(u_tr, u0[tr], beta)
            u_va = convex_blend(u_va, u0[va], beta)

            dmse_tr, k_tr = pairwise_dmse_magnitude(y[tr], u_tr, n_pairs=dmse_pairs, i1=i1_tr, i2=i2_tr)
            dmse_va, _    = pairwise_dmse_magnitude(y[va], u_va, n_pairs=dmse_pairs, k=k_tr, i1=i1_va, i2=i2_va)
            mags = magnitude_metrics(y[va], u_va, k_for_spread=k_tr)

            agg["dmse_mag"].append(dmse_va)
            agg["k_pair"].append(k_tr)
            for k in ["pearson_abs","spearman_abs","spread_ratio_abs","cmse_center"]:
                agg[k].append(float(mags[k]))

            taus.append(kendall_tau_safe(y[va], u_va))   # info
            rhos.append(pearson_safe(y[va], u_va))       # objective
            rmses.append(rmse(y[va], u_va))
            maes.append(mae(y[va], u_va))
            srec.append(balanced_sign_recall(y[va], u_va))

            logk2s.append((math.log(max(k_tr, 1e-12))**2) if np.isfinite(k_tr) and k_tr>0 else 10.0)
            sr = mags["spread_ratio_abs"]
            logsp2s.append((math.log(max(sr, 1e-12))**2) if np.isfinite(sr) and sr>0 else 10.0)

        out = {k: float(np.nanmean(v)) for k, v in agg.items()}
        out["kendall_tau"] = float(np.nanmean(taus))     # report only
        out["pearson"]     = float(np.nanmean(rhos))
        out["rmse"]        = float(np.nanmean(rmses))
        out["mae"]         = float(np.nanmean(maes))
        out["sign_recall_bal"] = float(np.nanmean(srec))
        out["pen_log_k2"]      = float(np.nanmean(logk2s))
        out["pen_log_spread2"] = float(np.nanmean(logsp2s))

        r = out["pearson"]
        r_term = (1.0 - r) if np.isfinite(r) else 1.0  # higher r => lower penalty

        sel = (
            w_dmse      * out["dmse_mag"] +
            w_cmse      * out["cmse_center"] +
            w_spread    * out["pen_log_spread2"] +
            w_pearson   * r_term +
            w_rmse      * out["rmse"] +
            w_sign_miss * max(0.0, 1.0 - out["sign_recall_bal"]) +
            w_k         * out["pen_log_k2"]
        )
        out["selection_score"] = float(sel)
        out["p"] = float(p); out["a"] = float(a); out["beta"] = float(beta)
        return out

    results: List[Dict[str,float]] = []
    for p in p_vals:
        for a in a_vals:
            for beta in b_vals:
                results.append(eval_pab(float(p), float(a), float(beta)))
    return results

# -------------------- Main --------------------
def main():
    ap = argparse.ArgumentParser(
        description="Signed-power with optional z-gain and identity blend: "
                    "u = (1-β)*tanh(a * atanh(sign(u0)*|u0|^p)) + β*u0. "
                    "Optimizes magnitude alignment while guarding spread, Pearson & scale."
    )
    # Data/CV
    ap.add_argument("--kfold", type=int, default=16)
    ap.add_argument("--seed", type=int, default=9299)
    ap.add_argument("--dmse_pairs", type=int, default=120000)

    # Source u0 (already Fisher-weighted compound)
    ap.add_argument("--input_col", type=str, default="compound", help="Column in CSV with Fisher-weighted compound.")

    # Search range for p
    ap.add_argument("--pmin", type=float, default=0.63)
    ap.add_argument("--pmax", type=float, default=0.73)
    ap.add_argument("--psteps", type=int, default=11, help="Inclusive steps.")

    # Optional z-gain
    ap.add_argument("--add_z_gain", action="store_true", help="Enable z-space gain a after signed power.")
    ap.add_argument("--a_min", type=float, default=0.63)
    ap.add_argument("--a_max", type=float, default=0.73)
    ap.add_argument("--a_steps", type=int, default=11, help="Inclusive steps for a-grid.")

    # Optional convex identity blend
    ap.add_argument("--use_convex_blend", action="store_true", help="Enable convex blend with identity: u = (1-β)*u_trans + β*u0.")
    ap.add_argument("--bmin", type=float, default=0.0, help="Minimum β in grid (0..1).")
    ap.add_argument("--bmax", type=float, default=0.20, help="Maximum β in grid (0..1).")
    ap.add_argument("--bsteps", type=int, default=21, help="Inclusive steps for β-grid.")

    # Objective weights
    ap.add_argument("--w_dmse",      type=float, default=1.00)
    ap.add_argument("--w_cmse",      type=float, default=0.50)
    ap.add_argument("--w_spread",    type=float, default=0.25)
    ap.add_argument("--w_pearson",   type=float, default=0.10, help="Penalty weight on (1 - Pearson r)")
    ap.add_argument("--w_rmse",      type=float, default=0.05)
    ap.add_argument("--w_sign_miss", type=float, default=0.00)
    ap.add_argument("--w_k",         type=float, default=0.50, help="Penalty weight for (log k_pair)^2")

    ap.add_argument("--topn", type=int, default=30)
    ap.add_argument("--export", type=str, default="", help="Write best params + metrics to JSON")

    args = ap.parse_args()

    df = load_joined()
    y  = df["score"].to_numpy(float)

    if args.input_col not in df.columns:
        print(f"[ERR] input_col '{args.input_col}' not found in CSV.", file=sys.stderr); sys.exit(3)
    u0 = np.clip(df[args.input_col].to_numpy(float), -1, 1)

    # Build grids
    p_vals = np.linspace(args.pmin, args.pmax, max(2, int(args.psteps)))
    a_vals = np.linspace(args.a_min, args.a_max, max(2, int(args.a_steps))) #if args.add_z_gain else np.array([1.0], dtype=float)
    b_vals = np.linspace(args.bmin, args.bmax, max(1, int(args.bsteps))) #if args.use_convex_blend else np.array([0.0], dtype=float)

    # Evaluate
    print(f"[INFO] evaluating grid |p|={len(p_vals)} × |a|={len(a_vals)} × |β|={len(b_vals)} with {args.kfold}-fold CV...", file=sys.stderr)
    results = evaluate_power_z_grid(
        y, u0,
        kfold=args.kfold, seed=args.seed, dmse_pairs=args.dmse_pairs,
        p_vals=p_vals, a_vals=a_vals, b_vals=b_vals,
        w_dmse=args.w_dmse, w_cmse=args.w_cmse, w_spread=args.w_spread,
        w_pearson=args.w_pearson, w_rmse=args.w_rmse, w_sign_miss=args.w_sign_miss,
        w_k=args.w_k
    )
    leaderboard = pd.DataFrame(results).sort_values("selection_score", ascending=True)
    best_row = leaderboard.iloc[0]
    best_p = float(best_row["p"]); best_a = float(best_row["a"]); best_b = float(best_row["beta"])

    # Baseline CV row for identity: p=1.0, a=1.0, beta=0.0 (pure identity also equals beta=1.0, but this is sufficient)
    want_id = (np.isclose(leaderboard["p"],1.0) & np.isclose(leaderboard["a"],1.0) & np.isclose(leaderboard["beta"],0.0))
    if not np.any(want_id):
        ident = evaluate_power_z_grid(
            y, u0, kfold=args.kfold, seed=args.seed, dmse_pairs=args.dmse_pairs,
            p_vals=np.array([1.0]), a_vals=np.array([1.0]), b_vals=np.array([0.0]),
            w_dmse=args.w_dmse, w_cmse=args.w_cmse, w_spread=args.w_spread,
            w_pearson=args.w_pearson, w_rmse=args.w_rmse, w_sign_miss=args.w_sign_miss,
            w_k=args.w_k
        )[0]
        base_cv = pd.Series(ident)
    else:
        base_cv = leaderboard[want_id].iloc[0]

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)

    print("\n=== CV Baseline (identity: p=1.0, a=1.0, beta=0.0) ===")
    print(base_cv.drop(labels=["selection_score","p","a","beta"], errors="ignore").to_frame().T.to_string(index=False))

    print(f"\n=== Leaderboard (top {args.topn} by selection_score; lower is better) ===")
    print(leaderboard.head(args.topn).to_string(index=False))

    print("\n--- Top 5 by dmse_mag (lower is better) ---")
    print(leaderboard.sort_values("dmse_mag", ascending=True).head(5).to_string(index=False))

    # ---------- Full-data metrics helpers ----------
    def full_metrics(p: float, a: float, beta: float) -> Dict[str, float]:
        i1_full, i2_full = _make_pair_indices(len(y), args.dmse_pairs, seed=args.seed*100003 + 99991)
        u_trans = power_then_zgain(u0, p, a)
        u = convex_blend(u_trans, u0, beta)
        dmse_full, k_pair_full = pairwise_dmse_magnitude(y, u, n_pairs=args.dmse_pairs, i1=i1_full, i2=i2_full)
        mags_full = magnitude_metrics(y, u, k_for_spread=k_pair_full)
        out = {
            "kendall_tau": kendall_tau_safe(y, u),  # (monotone-invariant; reported only)
            "pearson": pearson_safe(y, u),
            "rmse": rmse(y, u),
            "mae": mae(y, u),
            "sign_recall_bal": balanced_sign_recall(y, u),
            "dmse_mag": dmse_full,
            "cmse_center": mags_full["cmse_center"],
            "pearson_abs": mags_full["pearson_abs"],
            "spearman_abs": mags_full["spearman_abs"],
            "spread_ratio_abs": mags_full["spread_ratio_abs"],
            "k_pair": k_pair_full,
        }
        out["pen_log_spread2"] = (math.log(max(out["spread_ratio_abs"],1e-12))**2) if np.isfinite(out["spread_ratio_abs"]) and out["spread_ratio_abs"]>0 else float('nan')
        out["pen_log_k2"] = (math.log(max(k_pair_full,1e-12))**2) if k_pair_full>0 else float('nan')
        return out

    # ---------- Final full-data metrics: identity vs best ----------
    best_full = full_metrics(best_p, best_a, best_b)
    id_full   = full_metrics(1.0, 1.0, 0.0)

    # Pretty prints
    print("\n=== Best transform (refit on full data) ===")
    if abs(best_b) > 1e-12:
        print(f" Transform       : u = (1-{best_b:g}) * tanh({best_a:g} * atanh(sign(u0) * |u0|^{best_p:g})) + {best_b:g} * u0")
        deploy_eq = (
            f"u_trans = np.tanh({best_a:g} * np.arctanh(np.clip(np.sign(u0)*(np.abs(u0)**{best_p:g}), -0.999999, 0.999999)))\n"
            f"u = np.clip((1-{best_b:g})*u_trans + {best_b:g}*u0, -1.0, 1.0)"
        )
    else:
        if abs(best_a - 1.0) < 1e-12:
            print(f" Transform       : u = sign(u0) * |u0|^{best_p:g}")
            deploy_eq = f"u = np.sign(u0) * (np.abs(u0)**{best_p:g})"
        else:
            print(f" Transform       : u = tanh({best_a:g} * atanh(sign(u0) * |u0|^{best_p:g}))")
            deploy_eq = f"u = np.tanh({best_a:g} * np.arctanh(np.clip(np.sign(u0)*(np.abs(u0)**{best_p:g}), -0.999999, 0.999999)))"
    print(f" Best params     : p={best_p:.6f}, a={best_a:.6f}, beta={best_b:.6f}")
    print(" Note            : u ∈ [-1,1], sign-preserving, strictly monotone (for each fixed β).")

    metrics_order = [
        "kendall_tau","pearson","rmse","mae","sign_recall_bal",
        "dmse_mag","cmse_center","pearson_abs","spearman_abs",
        "spread_ratio_abs","k_pair","pen_log_k2","pen_log_spread2"
    ]
    comp_df = pd.DataFrame({
        "metric": metrics_order,
        "identity(p=1.0,a=1.0,β=0.0)": [id_full[m] for m in metrics_order],
        f"best(p={best_p:.4f},a={best_a:.4f},β={best_b:.4f})": [best_full[m] for m in metrics_order],
    })
    comp_df["delta(best-id)"] = comp_df[f"best(p={best_p:.4f},a={best_a:.4f},β={best_b:.4f})"] - comp_df["identity(p=1.0,a=1.0,β=0.0)"]

    disp = comp_df.copy()
    for col in disp.columns[1:]:
        disp[col] = disp[col].map(lambda v: f"{v:.6f}" if isinstance(v,(int,float,np.floating)) else v)

    print("\n=== Final Summary: Identity vs Best (full data) ===")
    print(disp.to_string(index=False))

    def print_block(title: str, params: str, stats: Dict[str, float]):
        print(f"\n--- {title} ---")
        if params: print(params)
        for k in metrics_order:
            print(f" {k:16s}= {stats[k]:.6f}")

    print_block("Identity (original)", "p = 1.0, a = 1.0, beta = 0.0", id_full)
    print_block("Best transform", f"p = {best_p:.6f}, a = {best_a:.6f}, beta = {best_b:.6f}", best_full)

    if args.export:
        payload = {
            "family": "signed_power_then_zgain_plus_blend",
            "params": {"p": best_p, "a": best_a, "beta": best_b},
            "equation": "u = (1-β)*tanh(a * atanh(sign(u0) * |u0|^p)) + β*u0",
            "u0_source": args.input_col,
            "metrics_full_best": best_full,
            "metrics_full_identity": id_full,
            "note": "Apply AFTER baked Fisher-weighting. Optional z-gain restores slope; convex blend lifts dispersion while preserving monotonicity.",
        }
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[OK] wrote best transform + identity metrics to {args.export}")

    print("\nOne-liner (NumPy) for deployment:")
    print(deploy_eq)

if __name__ == "__main__":
    main()
