#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JOINT training (Option A+): pcb + asymmetric tail(piecewise) + tied affine, with
explicit *u-symmetry* penalty to eliminate sign tail bias while keeping the
final affine stage symmetric (one slope a, shared intercept b).

Pipeline:
  u0 = apply_pcb(s; c, mc, me≈1)
  u  = tail_asym_piecewise(u0; c_tail, m_mid, m_pos, m_neg)   # can be asymmetric
  ŷ  = a * u + b,  with  b = mean(y) - a*mean(u)   (computed per fold; not optimized)

Key ideas vs legacy:
- Keep affine tied (prevents reintroducing sign bias linearly).
- Allow tail asymmetry to counter upstream skew (neg tails heavier than pos).
- Add a *distributional* symmetry penalty on u: match |u| quantiles by sign.

Objective (averaged over folds):
  w_rmse*RMSE + w_mae*MAE
+ w_q*(|ErrQ10|+|ErrQ90|) + w_tailgap*||ErrQ10|-|ErrQ90||
+ λ_spread*[log(spread_ratio_abs_u/target)]^2
+ λ_kpair *[log(k_pair_u/target)]^2
+ λ_cal   *[(CalSlope-1)^2 + (CalIntercept-0)^2]
+ λ_reg   *L2( (c,mc,me) vs anchor, tail slopes vs 1, log(a) )
+ λ_u_sym * SymPenalty_u(|u| pos vs neg)
+ λ_tail_tie * [log(m_pos) - log(m_neg)]^2     # optional soft tie

Notes:
- Default bounds keep pcb near legacy (me fixed at 1.0) and let tail act only
  at the extreme band (c_tail ≥ 0.93), with small range for tail slopes.
- CV stratifies by |s| (input magnitude) to be input-agnostic.

Author: you :)
"""

from __future__ import annotations
import sys, json, argparse, math, re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr, kendalltau
from corpus_analysis import paths

# -------------------- IO --------------------
TEXTS_DIR = Path(paths.GOLD_TEXTS_DIR)
CSV_PATH  = Path(paths.RA_SENTIMENT_CSV)
SCORE_RE  = re.compile(r"^\s*Score:\s*([-+]?\d*\.?\d+)\s*$")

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

    df["key"] = df["review_id"].astype(str).apply(reviewid_key)
    df["compound"] = pd.to_numeric(df["compound"], errors="coerce").clip(-1, 1)
    df = df.dropna(subset=["compound"])
    df_csv = df.drop_duplicates("key", keep="first")[["key","compound"]]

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

# -------------------- transforms --------------------
def pcb_abs(a: np.ndarray, c: float, mc: float, me: float) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    out = np.where(a <= c, mc * a, mc * c + me * (a - c))
    den = mc * c + me * (1.0 - c)
    den = max(den, 1e-12)
    return np.clip(out / den, 0.0, 1.0)

def apply_pcb(s: np.ndarray, c: float, mc: float, me: float) -> np.ndarray:
    return np.sign(s) * pcb_abs(np.abs(s), c, mc, me)

def tail_asym_piecewise(u: np.ndarray, c_tail: float, m_mid: float, m_pos: float, m_neg: float) -> np.ndarray:
    """
    Asymmetric (odd overall) tail adjuster with per-sign normalization.
    g(±1)=±1. mid-band slope shared, tail slopes differ by sign.
    """
    u = np.clip(u, -1.0, 1.0)
    sgn = np.sign(u); a = np.abs(u)
    mt = np.where(u >= 0.0, m_pos, m_neg)
    num = np.where(a <= c_tail, m_mid*a, m_mid*c_tail + mt*(a - c_tail))
    den_pos = max(m_mid*c_tail + m_pos*(1.0 - c_tail), 1e-12)
    den_neg = max(m_mid*c_tail + m_neg*(1.0 - c_tail), 1e-12)
    den = np.where(u >= 0.0, den_pos, den_neg)
    v = np.clip(num / den, 0.0, 1.0)
    return sgn * v

def fit_b_tied(y: np.ndarray, u: np.ndarray, a: float) -> float:
    """ closed-form intercept for tied-slope affine: b = mean(y) - a*mean(u) """
    return float(np.mean(y) - a*np.mean(u))

# -------------------- metrics --------------------
def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x)==0 or np.std(y)==0: return float("nan")
    return float(pearsonr(x, y)[0])

def _lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx2, sy2 = float(np.var(x)), float(np.var(y))
    r = _safe_corr(x, y)
    denom = sx2 + sy2 + (mx - my)**2
    return float(2 * r * (sx2**0.5) * (sy2**0.5) / denom) if denom>0 and np.isfinite(r) else float("nan")

def _explained_variance(y: np.ndarray, yhat: np.ndarray) -> float:
    vy = float(np.var(y))
    return float(1.0 - np.var(y - yhat) / vy) if vy>0 else float("nan")

def _calibration(y: np.ndarray, yhat: np.ndarray) -> Tuple[float,float]:
    my, mx = float(np.mean(y)), float(np.mean(yhat))
    vx = float(np.mean((yhat - mx)**2))
    if vx <= 0: return float("nan"), float(my)
    cov = float(np.mean((yhat - mx)*(y - my)))
    slope = cov / vx
    intercept = my - slope * mx
    return float(slope), float(intercept)

def metrics_predictive(y: np.ndarray, yhat: np.ndarray) -> Dict[str,float]:
    err = y - yhat
    ss_res = float(np.sum(err**2)); ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(err**2))); mae  = float(np.mean(np.abs(err)))
    medae = float(np.median(np.abs(err))); maxae = float(np.max(np.abs(err))) if err.size else float("nan")
    me, mede = float(np.mean(err)), float(np.median(err))
    q10, q90 = float(np.quantile(err, 0.10)), float(np.quantile(err, 0.90))
    p005 = float(np.mean(np.abs(err) <= 0.05)); p010 = float(np.mean(np.abs(err) <= 0.10)); p020 = float(np.mean(np.abs(err) <= 0.20))
    r = _safe_corr(y, yhat)
    try: srho = float(spearmanr(y, yhat)[0]) if y.size >= 3 else float("nan")
    except Exception: srho = float("nan")
    try: ktau = float(kendalltau(y, yhat)[0]) if y.size >= 3 else float("nan")
    except Exception: ktau = float("nan")
    ccc = _lin_ccc(y, yhat); evs = _explained_variance(y, yhat)
    slope, intercept = _calibration(y, yhat)
    vy = float(np.var(y)); vyp = float(np.var(yhat))
    var_ratio = float(vyp / vy) if vy > 0 else float("nan")
    sign_agree = float(np.mean(np.sign(y) == np.sign(yhat))) if y.size else float("nan")
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "MedAE": medae, "MaxAE": maxae,
            "ME": me, "MedE": mede, "ErrQ10": q10, "ErrQ90": q90,
            "Pct|E|<=0.05": p005, "Pct|E|<=0.10": p010, "Pct|E|<=0.20": p020,
            "Pearson": r, "Spearman": srho, "Kendall": ktau, "CCC": ccc, "ExplVar": evs,
            "CalSlope": slope, "CalIntercept": intercept, "VarRatio": var_ratio, "SignAgree": sign_agree}

# magnitude diagnostics on u vs y
def _make_pair_indices(n: int, n_pairs: int, seed: int) -> Tuple[np.ndarray,np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=n_pairs), rng.integers(0, n, size=n_pairs)

def pairwise_dmse_magnitude(y: np.ndarray, u: np.ndarray, n_pairs: int,
                            i1: Optional[np.ndarray]=None, i2: Optional[np.ndarray]=None,
                            k: Optional[float]=None) -> Tuple[float, float]:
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

def magnitude_metrics(y: np.ndarray, u: np.ndarray, k_for_spread: Optional[float]=None) -> Dict[str,float]:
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

# -------------------- CV scaffolding --------------------
def kfold_indices_stratified_by_abs_u(u: np.ndarray, k: int, seed: int, n_bins: int = 10):
    rng = np.random.default_rng(seed)
    a = np.abs(u)
    bins = np.quantile(a, np.linspace(0, 1, n_bins+1))
    bins[0] -= 1e-12; bins[-1] += 1e-12
    bucket_idx = np.digitize(a, bins[1:-1], right=False)
    per_bucket = [[] for _ in range(n_bins)]
    for i, b in enumerate(bucket_idx): per_bucket[b].append(i)
    folds = [ [] for _ in range(k) ]
    for bucket in per_bucket:
        bucket = np.array(bucket)
        rng.shuffle(bucket)
        parts = np.array_split(bucket, k)
        for j in range(k): folds[j].extend(parts[j].tolist())
    out = []
    all_idx = set(range(len(u)))
    for j in range(k):
        val = np.array(sorted(folds[j]), dtype=int)
        train = np.array(sorted(all_idx - set(val.tolist())), dtype=int)
        out.append((train, val))
    return out

# -------------------- symmetry penalty on u --------------------
def sign_tail_symmetry_penalty(u: np.ndarray, qs=(0.90, 0.95, 0.99)) -> float:
    """
    Compare |u| tails between u>0 and u<0; return sum of squared quantile gaps.
    Encourages |u| distribution to be symmetric across signs.
    """
    up = np.abs(u[u >= 0.0]); un = np.abs(u[u < 0.0])
    if up.size < 10 or un.size < 10: return 0.0
    gaps = []
    for q in qs:
        qp = float(np.quantile(up, q))
        qn = float(np.quantile(un, q))
        gaps.append((qp - qn) ** 2)
    return float(np.sum(gaps))

# -------------------- Objective --------------------
@dataclass
class ObjConfig:
    w_rmse: float; w_mae: float; w_q: float; w_tailgap: float
    spread_target: float; spread_lambda: float
    kpair_target: float;  kpair_lambda: float
    cal_lambda: float;    reg_lambda: float
    lambda_u_sym: float;  lambda_tail_tie: float
    freeze_pcb: bool

def logsq(x: float, target: float, lam: float) -> float:
    if lam<=0: return 0.0
    if not (np.isfinite(x) and x>0 and target and target>0): return 1e6
    return lam * (math.log(x/target)**2)

def pack_params(c, mc, me, c_tail, m_mid, m_pos, m_neg, log_a):
    return np.array([c, mc, me, c_tail, m_mid, m_pos, m_neg, log_a], dtype=float)

def unpack_params(theta):
    c, mc, me, c_tail, m_mid, m_pos, m_neg, log_a = map(float, theta)
    a = math.exp(log_a)  # ensure ≥0
    return c, mc, me, c_tail, m_mid, m_pos, m_neg, a

def cv_obj(theta: np.ndarray, y: np.ndarray, s_raw: np.ndarray,
           splits, pairs, cfg: ObjConfig, pcb_anchor=(0.71,0.547,1.00)):
    # Unpack & (optionally) freeze PCB
    c, mc, me, c_tail, m_mid, m_pos, m_neg, a = unpack_params(theta)
    if cfg.freeze_pcb:
        c, mc, me = pcb_anchor

    # Tight, safe clips (you can widen later)
    c      = float(np.clip(c,      0.69, 0.71))
    mc     = float(np.clip(mc,     0.53, 0.56))
    me     = float(np.clip(me,     1.00, 1.00))   # fixed 1.0 by default
    c_tail = float(np.clip(c_tail, 0.93, 0.97))
    m_mid  = float(np.clip(m_mid,  0.998, 1.002))
    m_pos  = float(np.clip(m_pos,  0.98, 1.06))
    m_neg  = float(np.clip(m_neg,  0.98, 1.06))

    fold_rows = []
    for (tr, va), (i1_tr, i2_tr, i1_va, i2_va) in zip(splits, pairs):
        # pcb → asymmetric tail
        u0_tr = apply_pcb(s_raw[tr], c, mc, me)
        u0_va = apply_pcb(s_raw[va], c, mc, me)

        u_tr = tail_asym_piecewise(u0_tr, c_tail, m_mid, m_pos, m_neg)
        u_va = tail_asym_piecewise(u0_va, c_tail, m_mid, m_pos, m_neg)

        # tied affine; closed-form b on TRAIN
        b_tr = fit_b_tied(y[tr], u_tr, a)
        yhat_va = a * u_va + b_tr

        mets = metrics_predictive(y[va], yhat_va)

        # magnitude diagnostics with k fitted on TRAIN, evaluated on VAL
        dmse_tr, k_train = pairwise_dmse_magnitude(y[tr], u_tr, n_pairs=i1_tr.size, i1=i1_tr, i2=i2_tr)
        dmse_va, _ = pairwise_dmse_magnitude(y[va], u_va, n_pairs=i1_va.size, i1=i1_va, i2=i2_va, k=k_train)
        mags = magnitude_metrics(y[va], u_va, k_for_spread=k_train)

        # symmetry penalty on the transformed signal (train & val averaged)
        pen_u_sym = 0.5 * (sign_tail_symmetry_penalty(u_tr) + sign_tail_symmetry_penalty(u_va))

        fold_rows.append({
            **mets,
            "dmse_mag": dmse_va,
            "k_pair": k_train,
            "spread_ratio_abs": mags["spread_ratio_abs"],
            "pen_u_sym": pen_u_sym
        })

    avg = {k: float(np.nanmean([r[k] for r in fold_rows])) for k in fold_rows[0].keys()}

    # penalties
    pen_spread = logsq(avg["spread_ratio_abs"], cfg.spread_target, cfg.spread_lambda)
    pen_kpair  = logsq(avg["k_pair"],          cfg.kpair_target,  cfg.kpair_lambda)
    pen_cal    = cfg.cal_lambda * ((avg["CalSlope"]-1.0)**2 + (avg["CalIntercept"]-0.0)**2)

    # priors toward legacy pcb & identity-ish tail; slope a near legacy-ish
    c0, mc0, me0 = pcb_anchor
    pen_reg = cfg.reg_lambda * (
        (c-c0)**2 + (mc-mc0)**2 + (me-me0)**2 +
        (m_mid-1.0)**2 + (m_pos-1.0)**2 + (m_neg-1.0)**2 + (math.log(max(a,1e-12)))**2
    )

    # symmetry & soft tie between tails
    pen_u_sym = cfg.lambda_u_sym * avg["pen_u_sym"]
    pen_tail_balance = cfg.lambda_tail_tie * (math.log(max(m_pos,1e-12)) - math.log(max(m_neg,1e-12)))**2

    obj = (cfg.w_rmse*avg["RMSE"] + cfg.w_mae*avg["MAE"]
           + cfg.w_q*(abs(avg["ErrQ10"]) + abs(avg["ErrQ90"]))
           + cfg.w_tailgap*abs(abs(avg["ErrQ10"]) - abs(avg["ErrQ90"]))
           + pen_spread + pen_kpair + pen_cal + pen_reg
           + pen_u_sym + pen_tail_balance)

    pars = (c, mc, me, c_tail, m_mid, m_pos, m_neg, a)
    return float(obj), avg, pars

# -------------------- Main --------------------
def main():
    ap = argparse.ArgumentParser(description="JOINT (Option A+): pcb + asymmetric tail(piecewise) + tied affine + u-symmetry penalty.")
    ap.add_argument("--kfold", type=int, default=12)
    ap.add_argument("--seed", type=int, default=13)

    # magnitude pairs
    ap.add_argument("--dmse_pairs", type=int, default=150000)
    ap.add_argument("--mag_seed",   type=int, default=777)

    # objective weights
    ap.add_argument("--w_rmse", type=float, default=1.0)
    ap.add_argument("--w_mae",  type=float, default=0.25)
    ap.add_argument("--w_q",    type=float, default=4.0)
    ap.add_argument("--w_tailgap", type=float, default=1.4)
    ap.add_argument("--spread_target", type=float, default=0.704)
    ap.add_argument("--spread_lambda", type=float, default=0.65)
    ap.add_argument("--kpair_target",  type=float, default=1.00)
    ap.add_argument("--kpair_lambda",  type=float, default=0.80)
    ap.add_argument("--cal_lambda",    type=float, default=1.20)
    ap.add_argument("--reg_lambda",    type=float, default=0.06)
    ap.add_argument("--lambda_u_sym",  type=float, default=12.0, help="Weight for |u|-tail symmetry penalty (higher→more symmetry).")
    ap.add_argument("--lambda_tail_tie", type=float, default=0.20, help="Soft tie between m_pos and m_neg in log-space.")
    ap.add_argument("--freeze_pcb", action="store_true", help="Hold pcb at legacy (c=0.71, mc=0.547, me=1.0)")

    # init (near legacy pcb, mild tail asym, ~0.51 slope)
    ap.add_argument("--init_pcb_c",  type=float, default=0.71)
    ap.add_argument("--init_pcb_mc", type=float, default=0.547)
    ap.add_argument("--init_pcb_me", type=float, default=1.00)
    ap.add_argument("--init_c_tail", type=float, default=0.95)
    ap.add_argument("--init_m_mid",  type=float, default=1.000)
    ap.add_argument("--init_m_pos",  type=float, default=1.02)
    ap.add_argument("--init_m_neg",  type=float, default=1.02)
    ap.add_argument("--init_a",      type=float, default=0.512)

    ap.add_argument("--export", type=str, default="")
    ap.add_argument("--dump_cv_preds", type=str, default="")

    # legacy comparator
    ap.add_argument("--legacy_pcb_c",  type=float, default=0.71)
    ap.add_argument("--legacy_pcb_mc", type=float, default=0.547)
    ap.add_argument("--legacy_pcb_me", type=float, default=1.00)
    ap.add_argument("--legacy_a",      type=float, default=0.5118324953)
    ap.add_argument("--legacy_b",      type=float, default=0.326401127)

    args = ap.parse_args()

    df = load_joined()
    y = df["score"].to_numpy(float)
    s = df["compound"].to_numpy(float)

    # CV splits (stratify on |s| to be input-agnostic)
    splits = kfold_indices_stratified_by_abs_u(s, args.kfold, args.seed, n_bins=10)
    fold_pairs = []
    for fold_id, (tr, va) in enumerate(splits):
        i1_tr, i2_tr = _make_pair_indices(len(tr), args.dmse_pairs, seed=args.mag_seed*100003 + 17*fold_id + 1)
        i1_va, i2_va = _make_pair_indices(len(va), args.dmse_pairs, seed=args.mag_seed*100003 + 17*fold_id + 2)
        fold_pairs.append((i1_tr, i2_tr, i1_va, i2_va))

    cfg = ObjConfig(
        w_rmse=args.w_rmse, w_mae=args.w_mae, w_q=args.w_q, w_tailgap=args.w_tailgap,
        spread_target=args.spread_target, spread_lambda=args.spread_lambda,
        kpair_target=args.kpair_target,   kpair_lambda=args.kpair_lambda,
        cal_lambda=args.cal_lambda, reg_lambda=args.reg_lambda,
        lambda_u_sym=args.lambda_u_sym, lambda_tail_tie=args.lambda_tail_tie,
        freeze_pcb=args.freeze_pcb
    )

    # initial theta (log for nonneg slope in affine)
    theta0 = pack_params(
        args.init_pcb_c, args.init_pcb_mc, args.init_pcb_me,
        args.init_c_tail, args.init_m_mid, args.init_m_pos, args.init_m_neg,
        math.log(max(args.init_a, 1e-6))
    )

    # Bounds: pcb near legacy, me locked; tail acts only at the very end; tied slope near legacy
    bounds = [
        (0.69, 0.71),                 # pcb c
        (0.53, 0.56),                 # pcb mc
        (1.00, 1.00),                 # pcb me  (locked)
        (0.93, 0.97),                 # c_tail  (extreme-only)
        (0.998, 1.002),               # m_mid   (≈ identity)
        (0.98,  1.06),                # m_pos   (allow asym correction)
        (0.98,  1.06),                # m_neg
        (math.log(0.49), math.log(0.56)),  # log a (tied)
    ]

    pcb_anchor = (0.71, 0.547, 1.00)

    def fun(theta):
        val, _, _ = cv_obj(theta, y, s, splits, fold_pairs, cfg, pcb_anchor)
        return val

    res = minimize(fun, theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 800, "ftol": 1e-9})
    if not res.success:
        print(f"[WARN] optimizer status: {res.status} msg={res.message}", file=sys.stderr)

    obj_cv, avg_cv, (c, mc, me, c_tail, m_mid, m_pos, m_neg, a) = cv_obj(res.x, y, s, splits, fold_pairs, cfg, pcb_anchor)

    # Optional OOF dump (with per-fold b)
    if args.dump_cv_preds:
        yhat_oof = np.empty_like(y); yhat_oof[:] = np.nan
        for (tr, va) in splits:
            u0_tr = apply_pcb(s[tr], c, mc, me)
            u_tr  = tail_asym_piecewise(u0_tr, c_tail, m_mid, m_pos, m_neg)
            b_tr  = fit_b_tied(y[tr], u_tr, a)

            u0_va = apply_pcb(s[va], c, mc, me)
            u_va  = tail_asym_piecewise(u0_va, c_tail, m_mid, m_pos, m_neg)
            yhat_oof[va] = a*u_va + b_tr

        pd.DataFrame({"key": df["key"].to_numpy(), "y_true": y, "yhat_oof": yhat_oof,
                      "residual": y - yhat_oof, "compound": s}).to_csv(args.dump_cv_preds, index=False)
        print(f"[OK] wrote CV predictions to {args.dump_cv_preds}")

    # Refit on FULL (compute b in closed form)
    u0_full = apply_pcb(s, c, mc, me)
    u_full  = tail_asym_piecewise(u0_full, c_tail, m_mid, m_pos, m_neg)
    b_full  = fit_b_tied(y, u_full, a)
    yhat_full = a * u_full + b_full
    mets_full = metrics_predictive(y, yhat_full)

    # magnitude on u
    i1_full, i2_full = _make_pair_indices(len(y), args.dmse_pairs, seed=args.mag_seed*100003 + 99991)
    dmse_full, kpair_full = pairwise_dmse_magnitude(y, u_full, n_pairs=args.dmse_pairs, i1=i1_full, i2=i2_full, k=None)
    mags_full = magnitude_metrics(y, u_full, k_for_spread=kpair_full)

    # Symmetry diagnostics on full u
    pen_u_sym_full = sign_tail_symmetry_penalty(u_full)

    print("\n=== JOINT pcb → tail(asym) → affine_tied (full-data report) ===")
    print(f" pcb params       : c={c:.6f}, mc={mc:.6f}, me={me:.6f}")
    print(f" tail params      : c_tail={c_tail:.6f}, m_mid={m_mid:.6f}, m_pos={m_pos:.6f}, m_neg={m_neg:.6f}")
    print(f" affine (tied)    : a={a:.6f}, b={b_full:.6f}")

    print("\n--- Full-data predictive metrics (rich) ---")
    order = ["R2","ExplVar","RMSE","MAE","MedAE","MaxAE","ME","MedE","ErrQ10","ErrQ90",
             "Pct|E|<=0.05","Pct|E|<=0.10","Pct|E|<=0.20",
             "Pearson","Spearman","Kendall","CCC","CalSlope","CalIntercept","VarRatio","SignAgree"]
    for k in order:
        v = mets_full.get(k, np.nan)
        print(f" {k:13s} : {v:.6f}" if isinstance(v,(int,float)) else f" {k:13s} : {v}")

    print("\n--- Full-data magnitude & symmetry diagnostics (on u) ---")
    print(f" dmse_mag         : {dmse_full:.6f}")
    print(f" spread_ratio_abs : {mags_full['spread_ratio_abs']:.6f}")
    print(f" k_pair (|Δu|→|Δy|): {kpair_full:.6f}")
    print(f" pen_u_sym(|u|)   : {pen_u_sym_full:.6f}   # lower = more symmetric")

    print("\n--- Cross-validated means (objective space) ---")
    # Add tailgap readout
    tailgap = abs(abs(avg_cv.get("ErrQ10", np.nan)) - abs(avg_cv.get("ErrQ90", np.nan)))
    for k, v in avg_cv.items():
        print(f" {k:22s} : {v:.6f}")
    print(f" TailGap | |Q10|-|Q90| | : {tailgap:.6f}")
    print(f" Objective (CV)          : {obj_cv:.6f}")

    # -------------------- LEGACY comparator --------------------
    u0_legacy = apply_pcb(s, args.legacy_pcb_c, args.legacy_pcb_mc, args.legacy_pcb_me)
    yhat_legacy = args.legacy_a * u0_legacy + args.legacy_b
    mets_legacy = metrics_predictive(y, yhat_legacy)
    dmse_leg, kpair_leg = pairwise_dmse_magnitude(y, u0_legacy, n_pairs=args.dmse_pairs,
                                                  i1=i1_full, i2=i2_full, k=None)
    mags_leg = magnitude_metrics(y, u0_legacy, k_for_spread=kpair_leg)

    # symmetry penalty for legacy
    pen_sym_leg = float(np.mean(np.abs(np.abs(u0_legacy[y>=0].mean()) - np.abs(u0_legacy[y<0].mean()))))

    print("\n=== LEGACY: pcb → fixed affine (full-data report) ===")
    print(f" pcb params       : c={args.legacy_pcb_c:.6f}, mc={args.legacy_pcb_mc:.6f}, me={args.legacy_pcb_me:.6f}")
    print(f" affine (fixed)   : a={args.legacy_a:.6f}, b={args.legacy_b:.6f}")
    print("\n--- Full-data predictive metrics (rich) [LEGACY] ---")
    for k in order:
        v = mets_legacy.get(k, np.nan)
        print(f" {k:13s} : {v:.6f}" if isinstance(v,(int,float)) else f" {k:13s} : {v}")
    print("\n--- Full-data magnitude & symmetry diagnostics (on u_legacy) ---")
    print(f" dmse_mag         : {dmse_leg:.6f}")
    print(f" spread_ratio_abs : {mags_leg['spread_ratio_abs']:.6f}")
    print(f" k_pair (|Δu|→|Δy|): {kpair_leg:.6f}")
    print(f" pen_u_sym(|u|)   : {pen_sym_leg:.6f}   # lower = more symmetric")

    # -------------------- Export --------------------
    if args.export:
        payload = {
            "pcb": {"c": float(c), "mc": float(mc), "me": float(me)},
            "tail_asym": {"c_tail": float(c_tail), "m_mid": float(m_mid), "m_pos": float(m_pos), "m_neg": float(m_neg)},
            "affine_tied": {"a": float(a), "b": float(b_full)},
            "cv_objective": float(obj_cv),
            "cv_means": avg_cv,
            "metrics_full": {k: (float(mets_full[k]) if k in mets_full and np.isfinite(mets_full[k]) else None) for k in order},
            "magnitude_full": {
                "dmse_mag": float(dmse_full),
                "spread_ratio_abs": float(mags_full["spread_ratio_abs"]),
                "k_pair": float(kpair_full),
                "pen_u_sym": float(pen_u_sym_full)
            },
            "legacy": {
                "pcb": {"c": float(args.legacy_pcb_c), "mc": float(args.legacy_pcb_mc), "me": float(args.legacy_pcb_me)},
                "affine": {"a": float(args.legacy_a), "b": float(args.legacy_b)},
                "metrics_full": {k: (float(mets_legacy[k]) if k in mets_legacy and np.isfinite(mets_legacy[k]) else None) for k in order},
                "magnitude_full": {"dmse_mag": float(dmse_leg), "spread_ratio_abs": float(mags_leg["spread_ratio_abs"]), "k_pair": float(kpair_leg)}
            },
            "note": "Deploy: u0=sign(s)*pcb(|s|); u=tail_asym_piecewise(u0); ŷ=a*u+b, with b = mean(y)-a*mean(u). "
                    "Objective includes u-symmetry penalty to eliminate sign tail bias."
        }
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[OK] wrote model to {args.export}")

    print("\nDeployment snippet:")
    print("def pcb_abs(a, c, mc, me):")
    print("    a = np.clip(a, 0.0, 1.0)")
    print("    out = np.where(a <= c, mc*a, mc*c + me*(a-c))")
    print("    den = mc*c + me*(1.0-c); den = max(den, 1e-12)")
    print("    return np.clip(out/den, 0.0, 1.0)")
    print("def apply_pcb(s, c, mc, me): return np.sign(s)*pcb_abs(np.abs(s), c, mc, me)")
    print("def tail_piece(u, c_tail, m_mid, m_pos, m_neg):")
    print("    u = np.clip(u, -1.0, 1.0); sgn=np.sign(u); a=np.abs(u); mt=np.where(u>=0,m_pos,m_neg)")
    print("    num = np.where(a<=c_tail, m_mid*a, m_mid*c_tail + mt*(a-c_tail))")
    print("    den_pos = max(m_mid*c_tail + m_pos*(1-c_tail), 1e-12)")
    print("    den_neg = max(m_mid*c_tail + m_neg*(1-c_tail), 1e-12)")
    print("    den = np.where(u>=0, den_pos, den_neg)")
    print("    return sgn*np.clip(num/den, 0.0, 1.0)")
    print("def fit_b_tied(y, u, a): return float(np.mean(y) - a*np.mean(u))")
    print("# yhat = a * tail_piece(apply_pcb(s, c, mc, 1.0), c_tail, m_mid, m_pos, m_neg) + b")

if __name__ == "__main__":
    main()
