"""Part A: Spearman correlation between the human "Score:" headers of the scored sample
and the model's compound score. Moved unchanged from ra_analysis_runner.py.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
import scipy.stats as stats

from corpus_analysis.evaluation.stats_helpers import (
    ensure_outdir,
    norm_id,
)


@dataclass
class SpearmanResult:
    n: int
    rho: float
    p: float
    unmatched_txt: int
    unmatched_csv: int


def run_spearman(txt_dir: Path, csv_path: Path, outdir: Path) -> SpearmanResult:
    if not txt_dir.exists():
        raise FileNotFoundError(f"Missing folder: {txt_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    # 1) load model scores
    model: dict[str, float] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            left = str(row["review_id"]).split(".txt", 1)[0]
            key = norm_id(left)
            try:
                model[key] = float(row["compound"])
            except (ValueError, TypeError):
                continue
    csv_keys = set(model)

    # 2) scan human scores
    human: list[float] = []
    pred: list[float] = []
    seen_txt: set[str] = set()
    score_re = re.compile(r"(?mi)^\s*score:\s*([0-9]+(?:\.[0-9]+)?)")

    for txt in txt_dir.glob("*.txt*"):  # matches “…txt__…”
        left = txt.name.split(".txt", 1)[0]
        key = norm_id(left)
        try:
            with txt.open(encoding="utf-8", errors="ignore") as f:
                head = f.read(4096)
            m = score_re.search(head)
            if not m:
                continue
            h = float(m.group(1))
        except Exception as e:
            logging.warning("TXT parse issue %s: %s", txt.name, e)
            continue

        if key in model:
            human.append(h)
            pred.append(model[key])
            seen_txt.add(key)

    n = len(human)
    if n < 2:
        raise RuntimeError("Still no matches – inspect a txt filename and its CSV review_id "
                           "to refine norm_id().")

    rho, p = stats.spearmanr(human, pred)
    unmatched_txt_keys = sorted(
        {norm_id(p.name.split('.txt', 1)[0]) for p in txt_dir.glob('*.txt*')} - seen_txt
    )
    unmatched_csv_keys = sorted(csv_keys - seen_txt)

    # Save diagnostics
    ensure_outdir(outdir)
    (outdir / "unmatched_txt_keys.txt").write_text("\n".join(unmatched_txt_keys), encoding="utf-8")
    (outdir / "unmatched_csv_keys.txt").write_text("\n".join(unmatched_csv_keys), encoding="utf-8")

    logging.info("Paired reviews: %d | Spearman rho=%.4f (p=%.2e)", n, rho, p)
    return SpearmanResult(n, float(rho), float(p), len(unmatched_txt_keys), len(unmatched_csv_keys))


def run_part_a(args) -> None:
    res = run_spearman(args.txt_dir, args.csv, args.outdir / "part_A")
    print(f"✅ Paired reviews: {res.n}")
    print(f"Spearman ρ = {res.rho:.4f}  (p = {res.p:.2e})")
    print(f"🧩 Unmatched TXT keys: {res.unmatched_txt}")
    print(f"🧩 Unmatched CSV keys: {res.unmatched_csv}")
