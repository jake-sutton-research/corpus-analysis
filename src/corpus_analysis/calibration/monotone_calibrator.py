"""Monotone calibrator experiment (isotonic / PCHIP with bagging and a parameter grid search).

Moved from review_analyser.py. Status: alternative approach, not called anywhere.

As committed, the function referred to `compounds` and `gold_scores`, which were never defined, and raised NameError
(docs/findings.md, B6). Its text is kept unchanged below as _calibration_as_committed(). Correction F19 adds the
wrapper calibration(compounds=None, gold_scores=None) at the end of this file: it supplies the two inputs, by default
the analyser's scores for the 300 human-scored reviews and the human scores on [-1, 1], built exactly as
quick_eval_main() builds them (the comments in the function describe the inputs that way). With the correction off
(CORPUS_ANALYSIS_LEGACY=1 or CORPUS_ANALYSIS_DISABLE_FIXES=F19) calling it raises the original NameError.
"""




def _calibration_as_committed():

    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from scipy.interpolate import PchipInterpolator

    # Optional plotting (only used if plot=True)
    import matplotlib.pyplot as plt

    def make_monotone_calibrator(
        compound_scores,
        human_scores,
        *,
        tau=0.20,          # keep sign-mismatch only if max(|r|,|g|) <= tau (near zero)
        beta=0.50,         # downweight kept mismatches
        K=25,              # number of isotonic bags
        jitter=0.05,       # FULL ±0.05 jitter (your label step width)
        eta=None,          # optional flip-noise shrinkage, e.g. 0.30 -> targets * 0.4
        add_tail_anchor=True,
        tail_x=0.98, tail_t=0.98,
        random_state=0,
        print_equations=True,
        grid_size=10,      # outputs grid_size intervals (nice and readable)
        plot=False,        # show plots of the learned mapping
        show=True          # call plt.show() if plotting
    ):
        """
        Fit a monotone, symmetry-preserving calibration for sentiment scores in [-1,1].
        Uses bagged isotonic regression on magnitudes with ±0.05 jitter + PCHIP smoothing.
        Anchors at (-1,-1), (0,0), (1,1) are enforced (via |r| anchors at 0->0 and 1->1, then sign).
        Prints piecewise cubic equations over a coarse grid; can also plot the mapping.

        Returns
        -------
        calibrate : callable
            Vectorized function mapping raw scores in [-1,1] to calibrated scores in [-1,1].
        f_mag : callable
            Magnitude-only mapping f:[0,1]->[0,1] (for inspection/plots).
        """

        r = np.asarray(compound_scores, dtype=float)
        g = np.asarray(human_scores, dtype=float)
        r = np.clip(r, -1.0, 1.0)
        g = np.clip(g, -1.0, 1.0)

        # Magnitudes & signs
        x = np.abs(r)
        t = np.abs(g)
        sr = np.sign(r)
        sg = np.sign(g)

        # Keep near-zero mismatches; drop confident sign conflicts
        mismatch = (sr != sg)
        keep = (~mismatch) | (np.maximum(x, t) <= float(tau))
        xk, tk, srk, sgk = x[keep], t[keep], sr[keep], sg[keep]

        # Weights: class balance (by gold sign) + consistency + confidence
        pos = (sgk > 0)
        neg = (sgk < 0)
        n_pos = int(pos.sum())
        n_neg = int(neg.sum())

        alpha_pos = 1.0
        alpha_neg = 1.0
        if n_pos > 0 and n_neg > 0:
            if n_pos > n_neg:
                alpha_neg = n_pos / n_neg
            elif n_neg > n_pos:
                alpha_pos = n_neg / n_pos

        w_class = np.where(pos, alpha_pos, np.where(neg, alpha_neg, 0.5))
        w_cons = np.where(srk == sgk, 1.0, float(beta))
        w_conf = 0.3 + 0.7 * np.minimum(xk, tk)
        w = w_class * w_cons * w_conf
        if not np.isfinite(w).all() or np.nanmax(w) == 0:
            w = np.ones_like(xk)

        # Optional label-flip shrinkage
        if eta is not None:
            tk = (1.0 - 2.0 * float(eta)) * tk
            tk = np.clip(tk, 0.0, 1.0)

        # Heavy anchors: 0->0 and 1->1 (full range usable)
        W = 100.0 * (np.median(w) if np.median(w) > 0 else 1.0)
        xa = [0.0, 1.0]
        ta = [0.0, 1.0]
        wa = [W, W]

        # Optional tail anchor to help extremes
        if add_tail_anchor and 0.0 < tail_x < 1.0:
            xa += [float(tail_x)]
            ta += [float(tail_t)]
            wa += [W / 2.0]

        X_fit = np.concatenate([xk, np.array(xa, dtype=float)])
        T_base = np.concatenate([tk, np.array(ta, dtype=float)])
        W_fit = np.concatenate([w,  np.array(wa, dtype=float)])

        # Coarse grid: grid_size+1 knots → grid_size cubic intervals
        grid = np.linspace(0.0, 1.0, grid_size + 1)
        preds = []
        rng = np.random.default_rng(int(random_state))

        for _ in range(int(K)):
            jittered = T_base.copy()
            n_data = tk.size
            jitter_noise = rng.uniform(-float(jitter), float(jitter), size=n_data)
            jittered[:n_data] = np.clip(jittered[:n_data] + jitter_noise, 0.0, 1.0)

            iso = IsotonicRegression(
                y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
            )
            iso.fit(X_fit, jittered, sample_weight=W_fit)
            preds.append(iso.predict(grid))

        y_avg = np.mean(preds, axis=0)

        # Strictly monotone, shape-preserving cubic Hermite spline
        f_smooth = PchipInterpolator(grid, y_avg, extrapolate=True)

        def f_mag(z):
            z = np.asarray(z, dtype=float)
            y = f_smooth(np.clip(z, 0.0, 1.0))
            return np.clip(y, 0.0, 1.0)

        def calibrate(r_):
            r_ = np.asarray(r_, dtype=float)
            return np.sign(r_) * f_mag(np.abs(np.clip(r_, -1.0, 1.0)))

        # ---- Print piecewise cubic equations ----
        if print_equations:
            print(f"\nFinal calibration mapping f(|r|): piecewise cubic with {grid_size} intervals")
            x_knots = f_smooth.x
            coeffs = f_smooth.c  # shape (4, n_intervals): rows [d, c, b, a]
            for i in range(len(x_knots) - 1):
                x0, x1 = x_knots[i], x_knots[i+1]
                d, c, b, a = coeffs[:, i]
                print(f"[{x0:.3f}, {x1:.3f}]: f(x) = "
                      f"{a:.8f} + {b:.8f}*(x-{x0:.3f}) "
                      f"+ {c:.8f}*(x-{x0:.3f})^2 "
                      f"+ {d:.8f}*(x-{x0:.3f})^3")

            print("\nApply sign symmetrically:  y_cal = sign(r) * f(|r|)")
            print("Anchors enforced: (-1,-1), (0,0), (1,1)")

        # ---- Optional plots (each as its own figure) ----
        if plot:
            # 1) Mapping curve f(|r|) vs |r|, with identity for reference
            xx = np.linspace(0.0, 1.0, 400)
            yy = f_mag(xx)
            plt.figure()
            plt.plot(xx, yy, label="f(|r|)")
            plt.plot(xx, xx, linestyle="--", label="identity")
            plt.title("Monotone calibration mapping on magnitudes")
            plt.xlabel("|r|")
            plt.ylabel("f(|r|)")
            plt.legend()
            if show: plt.show()

            # 2) Data check: gold magnitudes vs raw magnitudes (binned means) and f(|r|)
            #    (helps confirm we didn't over/under-smooth)
            bins = np.linspace(0.0, 1.0, grid_size + 1)
            inds = np.digitize(xk, bins) - 1
            bin_x = []
            bin_t = []
            for b in range(grid_size):
                mask = (inds == b)
                if np.any(mask):
                    bin_x.append(xk[mask].mean())
                    bin_t.append(tk[mask].mean())
            bin_x = np.array(bin_x); bin_t = np.array(bin_t)

            plt.figure()
            if bin_x.size > 0:
                plt.scatter(bin_x, bin_t, label="binned ⟨|gold|⟩", alpha=0.8)
            plt.plot(xx, yy, label="f(|r|)")
            plt.title("Calibration check: gold magnitudes vs mapping")
            plt.xlabel("|r| (raw)")
            plt.ylabel("|g| (gold)  /  f(|r|)")
            plt.legend()
            if show: plt.show()

        return calibrate, f_mag

    import numpy as np
    import itertools
    from dataclasses import dataclass
    from typing import Dict, Any, Iterable, Optional, Tuple

    # If you saved the function earlier, import it; otherwise paste its definition here.
    # from your_module import make_monotone_calibrator

    from sklearn.model_selection import KFold, GroupKFold

    def rmse(y_true, y_pred):
        y_true = np.asarray(y_true, float)
        y_pred = np.asarray(y_pred, float)
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @dataclass
    class GridResult:
        params: Dict[str, Any]
        mean_rmse: float
        std_rmse: float

    def run_param_grid_search(
        r: np.ndarray,
        g: np.ndarray,
        *,
        taus: Iterable[float] = (0.15, 0.20, 0.25),
        betas: Iterable[float] = (0.35, 0.50, 0.65),
        Ks: Iterable[int] = (10, 25, 50),
        fit_grid_sizes: Iterable[int] = (201, 401),  # internal spline knots (finer is safer)
        cv_folds: int = 5,
        groups: Optional[np.ndarray] = None,
        random_state: int = 42,
        eta: Optional[float] = None,     # keep None unless you want flip-noise shrinkage
        add_tail_anchor: bool = True,
        tail_x: float = 0.98,
        tail_t: float = 0.98,
    ) -> Tuple[GridResult, callable, callable]:
        """
        Grid-search over tau, beta, K, fit_grid_size to minimize CV RMSE.
        Returns (best_result, calibrate_fn, f_mag_fn) where the functions are refit on ALL data.
        """

        r = np.asarray(r, float)
        g = np.asarray(g, float)

        # Build cross-validation splitter
        if groups is not None:
            splitter = GroupKFold(n_splits=cv_folds)
            split_iter = splitter.split(r, g, groups=groups)
        else:
            splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            split_iter = splitter.split(r, g)

        # Materialize splits so we can reuse for all params
        splits = [(tr, va) for tr, va in split_iter]

        # Parameter grid
        param_grid = list(itertools.product(taus, betas, Ks, fit_grid_sizes))

        best: Optional[GridResult] = None

        for tau, beta, K, fit_grid in param_grid:
            fold_rmses = []

            for fold_idx, (tr, va) in enumerate(splits):
                r_tr, g_tr = r[tr], g[tr]
                r_va, g_va = r[va], g[va]

                # Different seed per fold for bagging, but deterministic overall
                seed = (random_state + 137 * fold_idx) % (2**31 - 1)

                calibrate, _ = make_monotone_calibrator(
                    r_tr, g_tr,
                    tau=tau,
                    beta=beta,
                    K=K,
                    jitter=0.05,             # full ±0.05 step
                    eta=eta,
                    add_tail_anchor=add_tail_anchor,
                    tail_x=tail_x,
                    tail_t=tail_t,
                    random_state=seed,
                    print_equations=False,
                    grid_size=fit_grid,      # INTERNAL fit grid (fine!)
                    plot=False
                )

                g_pred = calibrate(r_va)
                fold_rmses.append(rmse(g_va, g_pred))

            mean_rmse = float(np.mean(fold_rmses))
            std_rmse  = float(np.std(fold_rmses))

            result = GridResult(
                params={"tau": tau, "beta": beta, "K": K, "fit_grid_size": fit_grid},
                mean_rmse=mean_rmse,
                std_rmse=std_rmse
            )

            if (best is None) or (mean_rmse < best.mean_rmse - 1e-9) or \
               (abs(mean_rmse - best.mean_rmse) <= 1e-9 and std_rmse < best.std_rmse):
                best = result

        # Refit best model on ALL data; keep equations printed with a readable print grid (e.g., 10)
        calibrate_best, f_mag_best = make_monotone_calibrator(
            r, g,
            tau=best.params["tau"],
            beta=best.params["beta"],
            K=best.params["K"],
            jitter=0.05,
            eta=eta,
            add_tail_anchor=add_tail_anchor,
            tail_x=tail_x,
            tail_t=tail_t,
            random_state=random_state,
            print_equations=True,     # now print the final piecewise cubic
            grid_size=10,             # readable printed equations (10 intervals)
            plot=False
        )

        print("\n=== Best parameters (CV) ===")
        for k, v in best.params.items():
            print(f"{k}: {v}")
        print(f"CV mean RMSE: {best.mean_rmse:.6f}  (± {best.std_rmse:.6f})")

        return best, calibrate_best, f_mag_best

    """# r: model compound scores in [-1,1]
    # g: human gold scores in [-1,1], 0.05 steps
    # Optional: groups array (e.g., artist/release IDs) to prevent leakage
    best, calibrate, f_mag = run_param_grid_search(
        compounds, gold_scores,
        taus=(0.10,0.125,0.15,0.175,0.20),
        betas=(0,0.05,0.10),
        Ks=(25,30,35,50,60,75),
        fit_grid_sizes=(3,4,5,10),
        cv_folds=8,
        groups=None,           # or e.g. groups=artist_ids
        eta=None               # or try 0.25 / 0.30 in a separate run
    )

    # Apply best calibrator to all scores (or a test set)
    cal_compounds = calibrate(compounds)
    plot_pred_vs_gold(gold_scores, cal_compounds, title="Custom Model (Calibrated) vs Human Scores")"""



    # r: your model compound scores in [-1,1]
    # g: your human gold scores in [-1,1], stepped by 0.05
    calibrate, f_mag = make_monotone_calibrator(
        compounds, gold_scores,
        grid_size=3,       # prints 10 cubic segments
        jitter=0.05,       # full ±0.05 step jitter
        tau=0.15, beta=0.0,
        K=30,
        eta=0.0,          # or e.g. 0.30 if you want flip-noise shrinkage
        plot=True          # show the mapping + calibration check
    )

    # Calibrated scores
    cal_compounds = calibrate(compounds)


"""
    def _fisher_affine_fit(u_pred, y_true):
        u = np.clip(np.asarray(u_pred, float), -0.999999, 0.999999)
        y = np.clip(np.asarray(y_true, float), -0.999999, 0.999999)
        z_u = np.arctanh(u)
        z_y = np.arctanh(y)
        X = np.vstack([z_u, np.ones_like(z_u)]).T        # z_y ≈ s*z_u + b
        s, b = np.linalg.lstsq(X, z_y, rcond=None)[0]
        t = (b / s) if s != 0 else 0.0                   # since z_y = s*(z_u + t)
        return float(s), float(t)

    s, t = _fisher_affine_fit(compounds, gold_scores)
    print(s)
    print(t)
"""


def gold_compounds_and_scores():
    """Analyser scores and human scores ([-1, 1]) for the human-scored reviews, as in quick_eval_main() steps 1-3."""
    import re, warnings
    from pathlib import Path
    import numpy as np
    from corpus_analysis import paths
    from corpus_analysis.config import fix_enabled
    from corpus_analysis.sentiment.settings import LEXICON_PATH, SUBJECTS_PATH, CORPUS_PATH, N_PROCESS
    from corpus_analysis.sentiment.loaders import load_lexicon, load_subject_nouns, load_corpus, strip_gold_separator
    from corpus_analysis.sentiment.custom_vader import CustomVADER

    lexicon, modifier_types = load_lexicon(LEXICON_PATH)
    analyser = CustomVADER(lexicon, modifier_types, load_subject_nouns(SUBJECTS_PATH))
    by_slug = {rev["id"].split("::")[0]: rev for rev in load_corpus(CORPUS_PATH)}
    texts, scores, names = [], [], []
    for fn in sorted(Path(paths.GOLD_TEXTS_DIR).glob("*.txt")):
        try:
            hdr, body = fn.read_text(encoding="utf-8").strip().split("\n\n", 1)
            score = float(hdr.split(":", 1)[1].strip())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Could not parse {fn.name}: {e}")
            continue
        slug = fn.name.split(".txt", 1)[0]
        meta = by_slug.get(slug, {})
        if fix_enabled("F17") and not meta:
            meta = by_slug.get(slug + ".txt", {})
        artist, title = meta.get("artist_name", ""), meta.get("title", "")
        if not artist and "__" in fn.name:
            parts = fn.name.split("__")
            if len(parts) >= 2 and " - " in parts[1]:
                artist, title = parts[1].split(" - ", 1)
        texts.append(strip_gold_separator(body.strip()))
        scores.append((score / 5.0) - 1.0)
        names.append({t.lower() for n in (artist, title) if n for t in re.findall(r"\w+", n) if len(t) >= 3})
    docs = analyser.nlp.pipe(texts, batch_size=32, n_process=N_PROCESS)
    comps = [analyser.score_review(doc, nt)["compound"] for nt, doc in zip(names, docs)]
    return np.asarray(comps, dtype=np.float64), np.asarray(scores, dtype=np.float64)


def calibration(compounds=None, gold_scores=None):
    """FIX F19: run the committed calibration experiment with its two inputs supplied (see the module docstring)."""
    from corpus_analysis.config import fix_enabled
    if not fix_enabled("F19"):
        return _calibration_as_committed()          # original behaviour: NameError
    if compounds is None or gold_scores is None:
        compounds, gold_scores = gold_compounds_and_scores()
    g = globals()
    g["compounds"], g["gold_scores"] = compounds, gold_scores  # the committed body reads these two names
    try:
        return _calibration_as_committed()
    finally:
        g.pop("compounds", None); g.pop("gold_scores", None)
