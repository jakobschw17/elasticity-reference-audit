"""Recompute the reported comparisons from case-level errors using only NumPy."""

import csv
from itertools import combinations
from pathlib import Path
import numpy as np


def load(name):
    with (Path(__file__).parent / name).open() as f:
        return list(csv.DictReader(f))


scores = load("scores.csv")
refs = load("references.csv")
ids = np.random.default_rng(80015).choice(np.arange(1000, 1800), 64, replace=False)
if [int(a["case"]) for a in refs] != ids.tolist():
    raise ValueError("Unexpected panel or ordering")
ix = np.random.default_rng(80016).integers(0, 64, (20000, 64))
models = sorted({row["predictor"] for row in scores})
pairs = list(combinations(models, 2))
if len(pairs) != 15:
    raise ValueError("Expected 15 comparisons")


def boot(x):
    return x[ix].mean(axis=1)


def ci(x, comparisons=len(pairs)):
    alpha = 0.025 / comparisons
    return np.quantile(x, [alpha, 1 - alpha])


def ref(key):
    return np.array([float(a[key]) for a in refs])


def errs(model, target, weight="sites"):
    rows = [a for a in scores if a["predictor"] == model]
    if [int(a["case"]) for a in rows] != np.tile(ids, len(rows) // 64).tolist():
        raise ValueError("Unexpected predictor rows")
    values = np.array([float(a[target + "_" + weight]) for a in rows])
    return values.reshape(-1, 64)


print("Mean label shift and paired 95% interval (%)")
print(100 * ref("shift").mean(), 100 * ci(boot(ref("shift")), 1))
print("Mean relative L2 error (%)     archived    graded    uniform")
for model in models:
    means = [100 * errs(model, t).mean() for t in ("archive", "refined", "uniform")]
    print(f"{model:28s}", *(f"{m:9.5f}" for m in means))

print("\nHiPRL vs Efradeca. Positive gaps favor HiPRL.")
hi, eq = "linearno_official", "linearno_eq"
before = errs(eq, "archive")[0] - errs(hi, "archive")[0]
for name in ("archive", "refined", "uniform"):
    a, b = errs(hi, name)[0], errs(eq, name)[0]
    diff = b - a
    print(
        name,
        "gap (pp)",
        100 * diff.mean(),
        "adjusted interval",
        100 * ci(boot(diff)),
        "relative (%)",
        100 * diff.mean() / b.mean(),
        "wins",
        int((diff > 0).sum()),
    )
    if name == "archive":
        continue
    print("  absolute gap reduction interval (pp)", 100 * ci(abs(boot(before)) - abs(boot(diff))))
    print(
        "  area-weighted gap (pp)", 100 * (errs(eq, name, "area") - errs(hi, name, "area")).mean()
    )
    prefix = "uniform_" if name == "uniform" else ""
    actual = (diff * ref(prefix + "norm_ratio")).mean()
    shift = ref(prefix + "shift")
    zero_cross = np.hypot(errs(eq, "archive")[0], shift) - np.hypot(errs(hi, "archive")[0], shift)
    print(
        "  common denominator gap and zero-cross-term gap (pp)",
        100 * actual,
        100 * zero_cross.mean(),
    )
    print(
        "  hypothetical narrowing / actual narrowing",
        (before.mean() - zero_cross.mean()) / (before.mean() - actual),
    )


def assess(a, b, target):
    """a is the lower-error method under the archive."""
    s, t = errs(a, "archive"), errs(b, "archive")
    x, y = errs(a, target), errs(b, target)
    d = t.mean(0) - s.mean(0)
    e = y.mean(0) - x.mean(0)
    rel = d.mean() / t.mean()
    b0, b1 = boot(d), boot(e)
    good = t.mean() <= 0.025 and d.mean() >= 0.001 and rel >= 0.15 and ci(b0)[0] > 0
    rev = good and ci(b1)[1] < 0 and e.mean() <= -0.0005
    shr = (
        good
        and abs(e.mean()) <= 0.5 * d.mean()
        and abs(e.mean()) / max(x.mean(), y.mean()) <= 0.25 * rel
        and ci(abs(b0) - abs(b1))[0] > 0
    )
    for weight in ("sites", "area"):

        def gaps(key):
            return errs(b, key, weight).mean(1)[None, :] - errs(a, key, weight).mean(1)[:, None]

        old, new = gaps("archive"), gaps(target)
        rev = rev and old.min() > 0 and new.max() < 0
        shr = shr and old.min() > 0 and np.all(abs(new) < old)
    return rev, shr


print("\nScreen of all 15 pairs. Transolver++ reconstruction is diagnostic only.")
for a, b in pairs:
    if errs(a, "archive").mean() > errs(b, "archive").mean():
        a, b = b, a
    gates = np.all([assess(a, b, r) for r in ("refined", "uniform")], axis=0)
    if "transolver_pp_reconstructed" not in (a, b) and gates.any():
        print(a, b, "reversal", bool(gates[0]), "narrowing", bool(gates[1]))
