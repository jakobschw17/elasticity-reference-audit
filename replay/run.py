"""Recompute both focal predictors and all their errors from four public inputs."""

import os

for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[var] = "1"
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from graded import reference
from quadfield.mesh import recover, W
from quadfield.degree import solve_hp

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def inputs(folder, name, digest, ids):
    path = folder / ("Random_UnitCell_" + name + "_10.npy")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file {path}")
    return np.ascontiguousarray(np.moveaxis(np.load(path, mmap_mode="r")[..., ids], -1, 0))


def solve(task):
    i, xy = task
    coarse, _ = reference(xy, 2, 1)
    fine, _ = reference(xy, 4, 5)
    extra = reference(xy, 4, 7)[0] if i < 8 else None
    mesh = recover(xy)
    uniform, points, info = solve_hp(mesh, 4, 5, False)
    assert info["valid"] and np.max(np.abs(points.reshape(xy.shape) - xy)) < 1e-9
    return coarse, fine, uniform.reshape(-1), (mesh.det * W).ravel(), extra


def run(folder, workers):
    ids = np.random.default_rng(80015).choice(np.arange(1000, 1800), size=64, replace=False)
    stats = read("references.csv")
    assert [int(r["case"]) for r in stats] == ids.tolist()
    xy = inputs(
        folder, "XY", "29c615b7c8b0ef94252e4def4cd9999653b8759104619eb728b91a1cac5b665f", ids
    )
    y = inputs(
        folder, "sigma", "eb8102b580001bab80ee99bfc33289f727491e1d8edab2a4a94abc37a348fa1a", ids
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(solve, enumerate(xy)))
    coarse, fine, uniform, w, extra = zip(*out)
    fine, uniform, w = map(np.array, (fine, uniform, w))
    norm = lambda x: np.linalg.norm(x, axis=-1)
    d = norm(fine - y)

    def check(field, values, atol=2e-7):
        np.testing.assert_allclose(
            values, [float(row[field]) for row in stats[: len(values)]], rtol=0, atol=atol
        )

    check("shift", d / norm(y))
    check("norm_ratio", norm(fine) / norm(y))
    check("uniform_shift", norm(uniform - y) / norm(y))
    check("uniform_norm_ratio", norm(uniform) / norm(y))
    check("solver_fraction", norm(uniform - fine) / d, 2e-5)
    check("finer_fraction", norm(np.stack(extra[:8]) - fine[:8]) / d[:8], 2e-5)
    assert max(norm(np.stack(coarse) - y) / norm(y)) < 1e-7
    print("Reference checks passed. Mean change %.5f%%" % (100 * np.mean(d / norm(y))))
    from predict import hiprl, efradeca

    scores = read("scores.csv")
    for key, model, weight in [
        ("linearno_official", hiprl, "elas_LinearAttnNeuralOperator.pt"),
        ("linearno_eq", efradeca, "model.safetensors"),
    ]:
        pred = model(xy, folder / weight)
        want = [r for r in scores if r["predictor"] == key]
        assert [int(r["case"]) for r in want] == ids.tolist()
        for name, truth in [("archive", y), ("refined", fine), ("uniform", uniform)]:
            for unit, scale in [("sites", 1.0), ("area", np.sqrt(w))]:
                err = norm((pred - truth) * scale) / norm(truth * scale)
                target = [float(row[name + "_" + unit]) for row in want]
                np.testing.assert_allclose(err, target, rtol=0, atol=5e-6)
                print(
                    key,
                    name,
                    unit,
                    "mean %.6f%%" % (100 * err.mean()),
                    "max |replay - stored| %.3g" % max(abs(err - target)),
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so numerical checks are enabled.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    run(args.folder, args.workers)
