"""Decode tensor-product isoparametric Gauss observations. No stress input."""

import numpy as np
from scipy.spatial import cKDTree
from dataclasses import dataclass


def lagrange(x):
    return np.stack([x * (x - 1) * 0.5, 1 - x * x, x * (x + 1) * 0.5], -1)


def derivative(x):
    return np.stack([x - 0.5, -2 * x, x + 0.5], -1)


nodes = np.array([-1.0, 0.0, 1.0])
gp = np.array([0.0, -np.sqrt(0.6), np.sqrt(0.6)])
gw = np.array([8.0, 5.0, 5.0]) / 9.0
W = np.kron(gw, gw)


def basis(points):
    v = lagrange(points)
    g = derivative(points)
    return np.kron(v, v), np.stack([np.kron(g, v), np.kron(v, g)], 2)


B, G = basis(gp)
INV = np.linalg.inv(B)
SIDES = np.array([[0, 1, 2], [2, 5, 8], [8, 7, 6], [6, 3, 0]])


@dataclass
class Mesh:
    nodes: np.ndarray
    idx: np.ndarray
    det: np.ndarray
    grad: np.ndarray
    J: np.ndarray
    exterior: np.ndarray
    top: np.ndarray
    fixed: np.ndarray
    load: np.ndarray
    reconstruction: float
    shared: float


def det2(J):
    return J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]


def jac(x, g=G):
    return x.transpose(0, 2, 1)[:, None, :, :] @ g[None, :, :, :]


def geometry(nodes, idx):
    J = jac(nodes[idx])
    det = det2(J)
    grad = G[None, :, :, :] @ np.linalg.inv(J)
    return J, det, grad


def boundaries(idx):
    edges = idx[:, SIDES].reshape(-1, 3)
    key = np.sort(edges[:, [0, 2]], axis=1)
    _, a, j, c = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    mid = edges[a, 1]
    assert np.array_equal(edges[:, 1], mid[j])
    assert c.max() == 2
    assert np.all(np.bincount(j, edges[:, 0] - edges[:, 2])[c == 2] == 0)
    return edges[a[c == 1]]


def from_topology(y, idx):
    # idx represents a quotient of observed element-local nodes.
    x = INV @ y.reshape(-1, 9, 2)
    n = idx.max() + 1
    inds = idx.ravel()
    v = np.zeros((n, 2))
    np.add.at(v, inds, x.reshape(-1, 2))
    v /= np.bincount(inds)[:, None]
    raw = v[idx]
    shared = float(abs(raw - x).max())
    err = float(abs((B @ raw).reshape(y.shape) - y).max())
    J, det, grad = geometry(v, idx)
    ext = boundaries(idx)
    top = ext[np.all(abs(v[ext, 1] - 1) < 1.0e-9, 1)]
    fixed = np.abs(v[:, 1]) < 1.0e-9
    load = np.zeros((n, 2))
    # Integrate the vertical force on each curved edge using its arclength.
    length = np.linalg.norm(derivative(gp) @ v[top], axis=-1)
    force = 100 * (length * gw) @ lagrange(gp)
    np.add.at(load[:, 1], top.ravel(), force.ravel())
    return Mesh(v, idx, det, grad, J, ext, top, fixed, load, err, shared)


def recover(y, tol=1.0e-9):
    x = INV @ y.reshape(-1, 9, 2)
    n = x.size // 2
    u = x.reshape(-1, 2)
    pairs = cKDTree(u).query_pairs(tol, output_type="ndarray")
    representative = np.arange(n)
    if len(pairs):
        np.minimum.at(representative, pairs[:, 1], pairs[:, 0])
    _, ids = np.unique(representative, return_inverse=True)
    return from_topology(y, ids.reshape(-1, 9))


def surface_area(mesh):
    x = mesh.nodes[mesh.exterior]
    v = lagrange(gp) @ x
    d = derivative(gp) @ x
    # SIDES are clockwise in (xi,eta).
    return -float(np.sum((v[:, :, 0] * d[:, :, 1] - v[:, :, 1] * d[:, :, 0]) * gw)) * 0.5


def components(mesh):
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix

    u, v = mesh.exterior[:, [0, 2]].T
    edges = csr_matrix((np.ones(len(u)), (u, v)), shape=(len(mesh.nodes),) * 2)
    n, l = connected_components(edges, directed=False)
    return len(np.unique(l[u]))


# A quadratic tensor map has a Jacobian determinant of bidegree at most (3,3).
def bernstein(d):
    t = np.linspace(0, 1, 4)
    V = np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3], 1)
    _, g = basis(2 * t - 1)
    return np.linalg.inv(np.kron(V, V)), g


BI, BG = bernstein(3)


def cert(mesh, maxdepth=7):
    vals = det2(jac(mesh.nodes[mesh.idx], BG))
    controls = (vals @ BI.T).reshape(-1, 4, 4)
    bottom = float("inf")
    # Split each ambiguous patch into four with de Casteljau at t=1/2.
    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.25, 0.5, 0.25, 0.0],
            [0.125, 0.375, 0.375, 0.125],
        ]
    )
    L = [H, H[::-1, ::-1]]
    for depth in range(maxdepth + 1):
        m = float(controls[:, ::3, ::3].min())
        if m <= 0:
            return "negative", m, depth
        safe = controls.min((1, 2)) > 1.0e-13
        if safe.any():
            bottom = min(bottom, float(controls[safe].min()))
        if safe.all():
            return "positive", bottom, depth
        unresolved = controls[~safe]
        controls = np.concatenate([a @ unresolved @ b.T for a in L for b in L])
    return "unknown", float(controls.min()), maxdepth
