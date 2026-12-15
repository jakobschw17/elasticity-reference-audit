"""Conforming tensor p-elements restricted to one curved Q2 domain."""

import numpy as np
from scipy import sparse
from scipy.linalg import norm
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss
from quadfield.mesh import lagrange, gp, det2, W, cert
from quadfield.mechanics import tangent, stress, matrix, von


def strain_matrix(grad):
    g = grad[..., 0]
    h = grad[..., 1]
    z = np.zeros_like(g)
    return np.concatenate([np.stack([g, z, h], -1), np.stack([z, h, g], -1)], -2)


def basis1(nodes, t):
    # Nodal interpolants in an invertible Legendre basis.
    V = np.stack([Legendre.basis(j)(nodes) for j in range(len(nodes))], -1)
    M = np.linalg.inv(V)
    return tuple(
        np.stack([Legendre.basis(j).deriv(l)(t) for j in range(len(nodes))], -1) @ M for l in (0, 1)
    )


def tensor(nodes, t):
    h, d = basis1(nodes, t)
    return np.kron(h, h), np.stack([np.kron(d, h), np.kron(h, d)], -1)


def combine(x, y):
    # arbitrary correlated pairs rather than tensor grid
    a, b = x
    c, d = y

    def outer(u, v):
        return (u[:, :, None] * v[:, None, :]).reshape(len(u), -1)

    return outer(a, c), np.stack([outer(b, c), outer(a, d)], -1)


def derivative(X, reference):
    J = X.swapaxes(-1, -2) @ reference
    return strain_matrix(reference @ np.linalg.inv(J)), det2(J)


def observe(m, k, edges, lobatto, idx, nodes):
    j = np.searchsorted(edges, gp) - 1
    t = 2 * (gp - edges[j]) / (edges[j + 1] - edges[j]) - 1
    assert np.max(abs(t)) < 1 - 1.0e-10
    ix = idx.reshape(-1, k, k, idx.shape[-1])[:, j[:, None], j[None, :]].reshape(
        -1, 9, idx.shape[-1]
    )
    h, g = combine(basis1(lobatto, np.repeat(t, 3)), basis1(lobatto, np.tile(t, 3)))
    v = nodes[ix]
    x = (h[:, None, :] @ v)[..., 0, :]
    b, d = derivative(v, g)
    assert d.min() > 0
    return x, b, np.concatenate([ix, ix + len(nodes)], -1)


def build(m, p, k, graded):
    assert p in (2, 4)
    lob = (
        np.array([-1.0, 0.0, 1.0])
        if p == 2
        else np.array([-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0])
    )
    edges = -np.cos(np.linspace(0, np.pi, k + 1)) if graded else np.linspace(-1.0, 1.0, k + 1)
    assert k % 2
    pts = edges[:-1, None] + np.diff(edges)[:, None] * (lob + 1) * 0.5
    orig = lagrange(pts.ravel()).reshape(k, p + 1, 3)
    v = orig.reshape(-1, 3)
    coords = (
        (np.kron(v, v) @ m.nodes[m.idx])
        .reshape(len(m.idx), k, p + 1, k, p + 1, 2)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(-1, 2)
    )
    pairs = cKDTree(coords).query_pairs(5.0e-11, output_type="ndarray")
    parents = np.arange(len(coords))
    np.minimum.at(parents, pairs[:, 1], pairs[:, 0])
    ids, inv = np.unique(parents, return_inverse=True)
    nodes = coords[ids]
    assert (
        len(nodes) == len(m.idx) * (p * k) ** 2 + 32 * p * k
        and np.max(abs(nodes[inv] - coords)) < 1.0e-11
    )
    idx = inv.reshape(-1, (p + 1) ** 2)
    g, w = leggauss(p + 1)
    h, r = tensor(lob, g)
    b, d = derivative(nodes[idx][:, None, :, :], r)
    weights = d * np.kron(w, w)
    dof = np.concatenate((idx, idx + len(nodes)), axis=1)
    # Vertical traction on the top boundary from every local side.
    ix = idx.reshape(-1, p + 1, p + 1)
    sides = np.concatenate([ix[:, 0, :], ix[:, -1, :], ix[:, :, 0], ix[:, :, -1]])
    top = sides[(abs(nodes[sides, 1] - 1) < 1.0e-10).all(1)]
    assert len(top) == 10 * k
    left, right = basis1(lob, g)
    traction = 100.0 * (np.linalg.norm(right @ nodes[top], axis=-1) * w) @ left
    force = np.zeros((2, len(nodes)))
    np.add.at(force[1], top.ravel(), traction.ravel())
    fixed = nodes[:, 1] < 1.0e-10
    assert fixed.sum() == 10 * p * k + 1
    obs = observe(m, k, edges, lob, idx, nodes)
    return nodes, dof, b, weights, force.ravel(), np.flatnonzero(~np.tile(fixed, 2)), d.min(), obs


def stiff(b, C, w, dof, n):
    # contraction over all quadrature sites through a single Gram-like product per element
    K = np.empty((len(b), b.shape[2], b.shape[2]))
    for j in range(0, len(b), 160):
        ind = slice(j, j + 160)
        s = b[ind]
        g = C if C.ndim == 2 else C[ind]

        def flat(v):
            return v.transpose(0, 2, 1, 3).reshape(len(v), v.shape[2], -1)

        K[ind] = flat((s @ g) * w[ind, :, None, None]) @ flat(s).swapaxes(-1, -2)
    dof = dof.astype("int32")
    I = np.broadcast_to(dof[:, :, None], K.shape)
    J = np.broadcast_to(dof[:, None, :], K.shape)
    return sparse.coo_matrix((K.ravel(), (I.ravel(), J.ravel())), shape=(n, n)).tocsr()


def solve_hp(m, p, k, graded, limit=7, rtol=3e-9):
    nodes, dof, b, w, load, free, det, obs = build(m, p, k, graded)
    q = load * 0
    affine = 0.0
    for i, expected in [(0, [1.0, 0.0, 0.0]), (1, [0.0, 1.0, 0.0])]:
        v = np.zeros_like(q)
        v.reshape(2, -1)[i] = nodes[:, i]
        affine = max(affine, np.max(abs(np.squeeze(v[dof][:, None, None, :] @ b, -2) - expected)))
    for it in range(limit + 1):
        e = (q[dof][:, None, None, :] @ b)[..., 0, :]
        s = stress(e, 1)
        y = ((b @ s[..., None])[..., 0] * w[..., None]).sum(1)
        force = np.bincount(dof.ravel(), y.ravel(), minlength=len(q))
        r = load - force
        residual = norm(r[free]) / norm(load[free])
        if residual < (1.0e-10 if k == 1 else rtol):
            break
        if it == limit:
            raise RuntimeError("No convergence")
        C = tangent(np.zeros(3) if it == 0 else e, 1)
        K = stiff(b, C, w, dof, len(q))
        freeK = K[free][:, free].tocsc()
        del K
        q[free] += spsolve(freeK, r[free])
        del freeK
    x, bq, j = obs
    oq = (q[j][..., None, :] @ bq)[..., 0, :]
    z = von(matrix(stress(oq, 1)))
    fixed = nodes[:, 1] < 1.0e-10
    reaction = norm(force.reshape(2, -1)[:, fixed].sum(1) + load.reshape(2, -1).sum(1))
    cond = (1 + 2 * e[..., 0]) * (1 + 2 * e[..., 1]) - e[..., 2] ** 2
    # m is the exact parent mapping. Each child is a restriction by a positive affine map.
    ok = (
        cert(m)[0] == "positive"
        and det > 0
        and cond.min() > 0
        and abs(w.sum() - np.sum(m.det * W)) < 1.0e-8
        and affine < 1.0e-9
        and abs(load.sum() - 100.0) < 1.0e-8
        and reaction < 5.0e-6
        and residual < 2.0e-8
    )
    return (
        z,
        x,
        dict(
            nodes=len(nodes),
            n_elem=len(dof),
            det=det,
            area=w.sum(),
            affine=affine,
            load=load.sum(),
            minC=cond.min(),
            compliance=q @ load,
            integral=np.sum(w * von(matrix(s))),
            iterations=it,
            residual=residual,
            reaction=reaction,
            valid=bool(ok),
        ),
    )
