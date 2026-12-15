"""Comparison helpers used by the tests: JSON deep comparison with a numeric tolerance, exact text comparison,
CSV comparison (header/shape/text exact, numbers within tolerance)."""
import csv
import json
import math
from pathlib import Path

TOL = 1e-12


def diff_json(x, y, path="", tol=TOL):
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys():
            return [f"{path}: keys differ ({sorted(set(x) ^ set(y))[:5]})"]
        return [e for k in x for e in diff_json(x[k], y[k], f"{path}/{k}", tol)]
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return [f"{path}: length {len(x)} vs {len(y)}"]
        return [e for i, (p, q) in enumerate(zip(x, y)) for e in diff_json(p, q, f"{path}[{i}]", tol)]
    if isinstance(x, bool) or isinstance(y, bool) or x is None or y is None or isinstance(x, str) or isinstance(y, str):
        return [] if x == y else [f"{path}: {x!r} vs {y!r}"]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if math.isnan(x) and math.isnan(y):
            return []
        return [] if abs(x - y) <= tol else [f"{path}: {x!r} vs {y!r}"]
    return [] if x == y else [f"{path}: {x!r} vs {y!r}"]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_json_equal(expected_file, actual_file, tol=TOL, drop=()):
    x, y = load(expected_file), load(actual_file)
    for k in drop:
        if isinstance(x, dict):
            x.pop(k, None); y.pop(k, None)
    diffs = diff_json(x, y, tol=tol)
    assert not diffs, f"{Path(expected_file).name}: {len(diffs)} differences, first: {diffs[:5]}"


def assert_text_equal(expected_file, actual_file):
    a, b = Path(expected_file).read_text(encoding="utf-8"), Path(actual_file).read_text(encoding="utf-8")
    if a != b:
        la, lb = a.splitlines(), b.splitlines()
        first = next((i for i, (p, q) in enumerate(zip(la, lb)) if p != q), min(len(la), len(lb)))
        raise AssertionError(f"{Path(expected_file).name} differs at line {first + 1}:\n  expected: {la[first:first+1]}\n  actual:   {lb[first:first+1]}")


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def assert_csv_equal(expected_file, actual_file, tol=TOL):
    ra = list(csv.reader(open(expected_file, encoding="utf-8")))
    rb = list(csv.reader(open(actual_file, encoding="utf-8")))
    assert ra[0] == rb[0], f"{Path(expected_file).name}: column names differ"
    assert len(ra) == len(rb), f"{Path(expected_file).name}: row count {len(ra)} vs {len(rb)}"
    for i, (p, q) in enumerate(zip(ra, rb)):
        for u, v in zip(p, q):
            nu, nv = _num(u), _num(v)
            if nu is not None and nv is not None:
                if math.isnan(nu) and math.isnan(nv):
                    continue
                assert abs(nu - nv) <= tol, f"{Path(expected_file).name} row {i}: {u} vs {v}"
            else:
                assert u == v, f"{Path(expected_file).name} row {i}: {u!r} vs {v!r}"
