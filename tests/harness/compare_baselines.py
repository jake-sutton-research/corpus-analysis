"""Compare two baseline directories. Exit code 1 on any difference.
JSON: deep comparison, numbers within TOL. Text: exact. CSV: columns/shape/text exact, numbers within TOL. PNG: presence only."""
import json, sys, math, csv
from pathlib import Path
A, B = Path(sys.argv[1]), Path(sys.argv[2]); TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-12
SKIP_SUFFIX = {".err", ".png"}; SKIP_NAMES = {"log_custom.txt", "log_standard.txt"}
bad = []; stats = {"json": 0, "text": 0, "csv": 0, "png": 0}; maxdiff = 0.0
def cmp(x, y, path):
    global maxdiff
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys(): return [f"{path}: keys differ"]
        return [e for k in x for e in cmp(x[k], y[k], f"{path}/{k}")]
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): return [f"{path}: length {len(x)} vs {len(y)}"]
        return [e for i, (p, q) in enumerate(zip(x, y)) for e in cmp(p, q, f"{path}[{i}]")]
    if isinstance(x, bool) or isinstance(y, bool) or x is None or y is None or isinstance(x, str) or isinstance(y, str):
        return [] if x == y else [f"{path}: {x!r} vs {y!r}"]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if math.isnan(x) and math.isnan(y): return []
        d = abs(x - y); maxdiff = max(maxdiff, d)
        return [] if d <= TOL else [f"{path}: {x!r} vs {y!r}"]
    return [] if x == y else [f"{path}: type mismatch"]
def num(s):
    try: return float(s)
    except ValueError: return None
files_a = sorted(p.relative_to(A) for p in A.rglob("*") if p.is_file())
files_b = set(p.relative_to(B) for p in B.rglob("*") if p.is_file())
for rel in files_a:
    if rel.suffix == ".png":
        stats["png"] += 1
        if rel not in files_b: bad.append(f"{rel}: figure missing")
        continue
    if rel.suffix in SKIP_SUFFIX or rel.name in SKIP_NAMES: continue
    if rel not in files_b: bad.append(f"{rel}: missing"); continue
    a, b = A / rel, B / rel
    if rel.suffix == ".json":
        x, y = json.loads(a.read_text()), json.loads(b.read_text())
        if isinstance(x, dict): x.pop("study", None); y.pop("study", None)
        if rel.name == "other_constants.json":  # file locations are expected to change; compare the rest
            for k in [k for k in x if k.endswith("_PATH")]: x.pop(k, None); y.pop(k, None)
        errs = cmp(x, y, str(rel)); stats["json"] += 1
        bad += errs[:5]
    elif rel.suffix == ".csv":
        ra, rb = list(csv.reader(open(a, encoding="utf-8"))), list(csv.reader(open(b, encoding="utf-8"))); stats["csv"] += 1
        if len(ra) != len(rb) or ra[0] != rb[0]: bad.append(f"{rel}: shape/header differ"); continue
        for i, (p, q) in enumerate(zip(ra, rb)):
            for u, v in zip(p, q):
                nu, nv = num(u), num(v)
                if nu is not None and nv is not None:
                    if math.isnan(nu) and math.isnan(nv): continue
                    d = abs(nu - nv); maxdiff = max(maxdiff, d)
                    if d > TOL: bad.append(f"{rel} row {i}: {u} vs {v}"); break
                elif u != v: bad.append(f"{rel} row {i}: {u!r} vs {v!r}"); break
    else:
        stats["text"] += 1
        if a.read_bytes() != b.read_bytes(): bad.append(f"{rel}: text differs")
extra = [str(r) for r in sorted(files_b - set(files_a)) if r.suffix not in SKIP_SUFFIX]
print(f"compared: {stats['json']} JSON, {stats['text']} text, {stats['csv']} CSV, {stats['png']} figures present | max numeric difference {maxdiff:.3g} | tolerance {TOL:g}")
if extra: print("only in second:", extra[:10])
if bad:
    print(f"DIFFERENCES: {len(bad)}"); [print("  ", e[:200]) for e in bad[:25]]; sys.exit(1)
print("IDENTICAL within tolerance")
