"""Summarise the runs written by retune_comparison.py: agreement with the 300 human scores, in-sample and out-of-fold,
with a paired bootstrap for the differences. Reads only; prints a report and writes summary.json to --out.

    python experiments/calibration/retune_report.py --runs /tmp/retune/runs --out /tmp/retune
Run folders must be named <mode>_<space>_s<seed>, mode being "fixed" (corrections on) or "orig" (original behaviour).
"""
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, kendalltau, pearsonr


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mae = float(np.mean(np.abs(y - p)))
    neg, pos = y < -mae / 2, y > mae / 2          # same definition as quick_eval_main()
    return {"spearman": float(spearmanr(y, p)[0]), "kendall": float(kendalltau(y, p)[0]), "pearson": float(pearsonr(y, p)[0]),
            "rmse": float(math.sqrt(np.mean((y - p) ** 2))), "mae": mae,
            "neg_recall": float(np.mean(p[neg] < 0)) if neg.any() else float("nan"), "n_neg": int(neg.sum()),
            "pos_recall": float(np.mean(p[pos] > 0)) if pos.any() else float("nan"), "n_pos": int(pos.sum())}


def boot_diff(y, a, b, n=10000, seed=0):
    """Paired bootstrap over reviews of metric(a) - metric(b) for Kendall, Spearman and RMSE."""
    rng = np.random.default_rng(seed); y, a, b = map(np.asarray, (y, a, b)); N = len(y)
    d = {"kendall": [], "spearman": [], "rmse": []}
    for _ in range(n):
        i = rng.integers(0, N, N)
        d["kendall"].append(kendalltau(y[i], a[i])[0] - kendalltau(y[i], b[i])[0])
        d["spearman"].append(spearmanr(y[i], a[i])[0] - spearmanr(y[i], b[i])[0])
        d["rmse"].append(math.sqrt(np.mean((y[i] - a[i]) ** 2)) - math.sqrt(np.mean((y[i] - b[i]) ** 2)))
    return {k: {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "p_gt0": float(np.mean(np.asarray(v) > 0))}
            for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--stored-csv", default="data/processed/ra_sentiment.csv")
    a = ap.parse_args()
    runs = {}
    for d in sorted(Path(a.runs).iterdir()):
        if not d.is_dir() or not (d / "full.json").exists() or len(list(d.glob("fold*.json"))) < 5:
            continue
        mode, space, seed = d.name.split("_")
        meta = json.loads((d / "meta.json").read_text()); y = np.array(meta["y"])
        oof = np.full(len(y), np.nan); fold_params = []
        for f in sorted(d.glob("fold*.json")):
            r = json.loads(f.read_text()); te = r["test_idx"]; oof[te] = np.array(r["pred"])[te]; fold_params.append(r["params"])
        full = json.loads((d / "full.json").read_text())
        assert not np.isnan(oof).any()
        runs.setdefault((mode, space), []).append({"seed": seed, "oof": oof, "full_pred": np.array(full["pred"]), "full_params": full["params"],
                                                    "fold_params": fold_params, "committed": np.array(json.loads((d / "committed.json").read_text())["pred"]),
                                                    "y": y, "files": meta["files"]})
    if not runs:
        sys.exit("no complete runs")
    any_run = next(iter(runs.values()))[0]; y, files = any_run["y"], any_run["files"]
    summary = {"n": len(y), "rows": [], "differences": []}
    def row(label, pred, kind):
        m = metrics(y, pred); summary["rows"].append({"label": label, "kind": kind, **m})
        print(f"{label:58s} {m['spearman']:.4f} {m['kendall']:.4f} {m['pearson']:.4f} {m['rmse']:.4f} {m['mae']:.4f} {m['neg_recall']:.3f} {m['pos_recall']:.3f}")
    print(f"{'':58s} spearm kendal pears  rmse   mae    negR  posR")
    refs = {}
    for mode in ("orig", "fixed"):
        for (m_, s_), rs in runs.items():
            if m_ == mode:
                refs[mode] = rs[0]["committed"]; row(f"{mode}: committed parameters, no re-tune", refs[mode], "reference"); break
    try:  # scores stored in the corpus file for the same 300 reviews
        stored = {r["review_id"].split("::")[0]: float(r["compound"]) for r in csv.DictReader(open(a.stored_csv, encoding="utf-8"))}
        sp = [stored.get(f.split(".txt", 1)[0] + ".txt") for f in files]
        if all(v is not None for v in sp):
            refs["stored"] = np.array(sp); row("scores stored in ra_sentiment.csv", refs["stored"], "reference")
    except FileNotFoundError:
        pass
    avg = {}
    for (mode, space), rs in sorted(runs.items()):
        for r in rs:
            row(f"{mode}/{space} seed {r['seed'][1:]}: out-of-fold", r["oof"], "oof_seed")
            row(f"{mode}/{space} seed {r['seed'][1:]}: tuned on all 300 (in-sample)", r["full_pred"], "insample_seed")
        avg[(mode, space)] = np.mean([r["oof"] for r in rs], axis=0)
        row(f"{mode}/{space}: out-of-fold, mean of {len(rs)} seeds' scores", avg[(mode, space)], "oof_avg")
    print("\npaired bootstrap, 95% interval of (first - second); RMSE: negative = first is better")
    def diff(la, pa, lb, pb):
        ma, mb = metrics(y, pa), metrics(y, pb); b = boot_diff(y, pa, pb, n=a.boot)
        summary["differences"].append({"first": la, "second": lb, **{k: {"diff": ma[k] - mb[k], **b[k]} for k in b}})
        print(f"{la} - {lb}")
        for k in b:
            print(f"   {k:9s} {ma[k]-mb[k]:+.4f}  [{b[k]['lo']:+.4f}, {b[k]['hi']:+.4f}]  share of resamples > 0: {b[k]['p_gt0']:.3f}")
    for space in ("repo", "wide"):
        if ("fixed", space) in avg:
            for ref in ("orig", "stored"):
                if ref in refs: diff(f"fixed/{space} out-of-fold", avg[("fixed", space)], f"reference:{ref}", refs[ref])
            if ("orig", space) in avg:
                diff(f"fixed/{space} out-of-fold", avg[("fixed", space)], f"orig/{space} out-of-fold", avg[("orig", space)])
                diff(f"orig/{space} out-of-fold", avg[("orig", space)], "reference:orig", refs["orig"])
    summary["params"] = {f"{m}_{s}_{r['seed']}": r["full_params"] for (m, s), rs in runs.items() for r in rs}
    Path(a.out, "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
