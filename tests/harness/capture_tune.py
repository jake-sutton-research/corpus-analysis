"""Fixed-seed single-objective tuning run on the ORIGINAL code (small trial count)."""
import json, sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import review_analyser as ra
res = ra.tune(n_splits_outer=5, n_splits_inner=2, nested=False, shuffle=True, random_state=1, n_trials=6,
              multi_objective=False, w_tau=1.0, w_rmse=0.25, w_signrecall=0.75, tie_rate_penalty=0.0,
              target_pred_std_frac=0.50, var_reg_alpha=0.00, ensemble_top_k=3, n_quantile_bins=6, min_bin_size=3,
              y_bins_fallback=(-1.0, -0.25, 0.0, 0.25, 0.50, 1.01))
def f(x):
    if isinstance(x, dict): return {str(k): f(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [f(v) for v in x]
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    return x if isinstance(x, (int, float, str, bool, type(None))) else repr(x)
json.dump(f(res), open(sys.argv[1], "w"), indent=1, sort_keys=True)
