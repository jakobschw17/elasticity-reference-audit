"""Small-strain pressure-eliminated membrane, independent Qp reference implementation."""

from time import perf_counter
import numpy as np
from scipy.special import roots_legendre
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

C1, C2 = 186300.0, 9790.0
# At zero displacement dS = mu * (dC + tr(dC) I).
MU = 2 * C1 + 10 * C2
G = np.array([0.0, -np.sqrt(3 / 5), np.sqrt(3 / 5)])


def poly(s, derivative=False):
    if derivative:
        return np.stack((s * 0, s * 0 + 1, 2 * s), axis=-1)
    return np.stack((s * 0 + 1, s, s * s), axis=-1)


def lag(t, p):
    """Equispaced nodes. Direct product and derivative by the product rule."""
    x = np.arange(p + 1) * 2 / p - 1
    v = np.ones((len(t), p + 1))
    w = np.zeros_like(v)
    for i, a in enumerate(x):
        for j, b in enumerate(x):
            if i != j:
                f = (t - b) / (a - b)
                w[:, i] = w[:, i] * f + v[:, i] / (a - b)
                v[:, i] *= f
    return v, w


def derivative(s, t, p):
    m, dm = lag(s, p)
    n, dn = lag(t, p)
    return (
        (dm[:, :, None] * n[:, None, :]).reshape(len(s), -1),
        (m[:, :, None] * dn[:, None, :]).reshape(len(s), -1),
    )


def grid_number(x):
    """Join endpoint vertices, then every edge by oriented vertex pair."""
    ne, N = x.shape[0:2]
    base = np.full((ne, N, N), -1)
    vtx = x[:, :: N - 1, :: N - 1].reshape(-1, 2)
    same = np.max(abs(vtx[:, None] - vtx), axis=-1) < 1.0e-10
    v, idx = np.unique(np.argmax(same, axis=1), return_inverse=True)
    base[:, :: N - 1, :: N - 1] = idx.reshape(ne, 2, 2)
    offset = len(v)
    seen = {}
    mult = {}
    for tile in base:
        for edge in (tile[0], tile[-1], tile[:, 0], tile[:, -1]):
            if edge[0] > edge[-1]:
                edge = edge[::-1]
            pair = int(edge[0]), int(edge[-1])
            if pair not in seen:
                seen[pair] = np.arange(offset, offset + N - 2)
                offset += N - 2
            edge[1:-1] = seen[pair]
            mult[pair] = mult.get(pair, 0) + 1
    assert max(mult.values()) == 2 and sum(n == 1 for n in mult.values()) == 64
    ni = ne * (N - 2) ** 2
    base[:, 1:-1, 1:-1] = np.arange(offset, offset + ni).reshape(ne, N - 2, N - 2)
    nodes = np.zeros((offset + ni, 2))
    nodes[base] = x
    continuity = np.max(abs(nodes[base] - x))
    assert continuity < 1e-8 and len(nodes) == 108 * (N - 1) ** 2 + 32 * (N - 1)
    return nodes, base, continuity


class Field:
    def __init__(self, xy, p=4, k=5):
        self.p, self.k = p, k
        q = 3 if p == 2 else 6
        g, gw = roots_legendre(q)
        self.g, self.gw = g, gw
        self.edges = edges = -np.cos(np.arange(k + 1) * np.pi / k)
        self.half = np.diff(edges) / 2
        self.mid = (edges[:-1] + edges[1:]) / 2
        ref = np.kron(poly(G), poly(G))
        coef = np.linalg.solve(ref, xy.reshape(108, 9, 2))
        self.coef = coef
        axis = np.r_[(edges[:-1, None] + self.half[:, None] * 2 * np.arange(p) / p).ravel(), 1.0]
        parent = np.kron(poly(axis), poly(axis)) @ coef
        nodes, grid, self.shared = grid_number(parent.reshape(108, len(axis), len(axis), 2))
        self.nodes = nodes
        block = np.arange(k)[:, None] * p + np.arange(p + 1)
        ix = grid[:, block[:, None, :, None], block[None, :, None, :]]
        self.cell = ix.reshape(108 * k * k, -1)
        self.n = len(nodes)
        self.dof = (
            (2 * self.cell[..., None] + np.arange(2)).reshape(len(self.cell), -1).astype("int32")
        )
        self.fixed = np.flatnonzero(abs(nodes[:, 1]) < 1e-10)
        assert len(self.fixed) == 10 * k * p + 1
        self.free = np.flatnonzero(np.repeat(abs(nodes[:, 1]) >= 1e-10, 2))
        self.load = self.boundary()
        # Evaluate the physical derivative of child shape functions, using exact
        # parent geometry differentiation, independently of nodal interpolation.
        s = self.mid[:, None] + self.half[:, None] * g

        def tab(a, b):
            return (
                (np.kron(a, b) @ coef)
                .reshape(108, k, q, k, q, 2)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, q * q, 2)
            )

        m = poly(s.ravel())
        d = (poly(s, True) * self.half[:, None, None]).reshape(-1, 3)
        ds, dt = tab(d, m), tab(m, d)
        rx, ry = derivative(np.repeat(g, q), np.tile(g, q), p)
        self.x, self.y, det = self.transform(ds, dt, rx, ry)
        self.w = det * np.outer(gw, gw).ravel()
        self.det = det.min()
        self.affine = max(
            np.max(abs(self.x @ nodes[self.cell] - [1, 0])),
            np.max(abs(self.y @ nodes[self.cell] - [0, 1])),
        )
        assert self.affine < 1.0e-8
        self.obs = self.readout(xy)

    @staticmethod
    def transform(ds, dt, rx, ry):
        a, b = ds[..., 0, None], ds[..., 1, None]
        c, d = dt[..., 0, None], dt[..., 1, None]
        jac = a * d - b * c
        assert np.min(jac) > 0
        return (d * rx - b * ry) / jac, (a * ry - c * rx) / jac, jac[..., 0]

    def readout(self, xy):
        p, k = self.p, self.k
        j = np.searchsorted(self.edges, G) - 1
        loc = (G - self.mid[j]) / self.half[j]
        assert abs(loc).max() < 1.0 - 1.0e-12
        block = self.cell.reshape(108, k, k, -1)[:, j[:, None], j[None, :]].reshape(108, 9, -1)
        rx, ry = derivative(np.repeat(loc, 3), np.tile(loc, 3), p)
        # Direct derivatives of parent geometry at observation points.
        d = poly(G, True) * self.half[j, None]
        m = poly(G)
        sx, sy, det = self.transform(np.kron(d, m) @ self.coef, np.kron(m, d) @ self.coef, rx, ry)
        v, _ = lag(loc, p)
        self.xy_error = np.max(
            abs(np.einsum("qn,eqnd->eqd", np.kron(v, v), self.nodes[block]).reshape(-1, 2) - xy)
        )
        assert self.xy_error < 1.0e-8
        return block, sx, sy

    def boundary(self):
        faces = self.cell.reshape(-1, self.p + 1, self.p + 1)
        force = np.zeros_like(self.nodes)
        count = 0
        v, d = lag(self.g, self.p)
        for side in (faces[:, 0], faces[:, -1], faces[:, :, 0], faces[:, :, -1]):
            which = side[np.max(abs(self.nodes[side, 1] - 1), axis=1) < 1.0e-10]
            count += len(which)
            length = np.sqrt(np.sum((d @ self.nodes[which]) ** 2, axis=-1))
            np.add.at(force[:, 1], which, 100 * (length * self.gw) @ v)
        assert count == 10 * self.k and abs(force.sum() - 100.0) < 1.0e-8
        return force.ravel()

    def tangent(self):
        """Assemble four blocks of the tangent at the undeformed state."""
        x, y = self.x, self.y
        t = (MU * self.w)[..., None]
        u, v = (t * x).swapaxes(1, 2), (t * y).swapaxes(1, 2)
        a, b, c = u @ x, v @ y, u @ y
        dof = self.dof
        z = np.empty((len(dof), dof.shape[1], dof.shape[1]))
        z[:, ::2, ::2] = 4 * a + b
        z[:, 1::2, 1::2] = 4 * b + a
        z[:, ::2, 1::2] = 2 * c + c.transpose(0, 2, 1)
        z[:, 1::2, ::2] = z[:, ::2, 1::2].transpose(0, 2, 1)
        rows = np.repeat(dof, dof.shape[1], axis=1)
        cols = np.tile(dof, (1, dof.shape[1]))
        mat = coo_matrix(
            (z.ravel(), (rows.ravel(), cols.ravel())), shape=(self.load.size,) * 2
        ).tocsc()
        return mat[:, self.free][self.free, :]

    def stress(self, u, obs=False):
        if obs:
            cells, x, y = self.obs
            vals = u.reshape(-1, 2)[cells]
            du = np.einsum("eqn,eqnd->eqd", x, vals)
            dv = np.einsum("eqn,eqnd->eqd", y, vals)
        else:
            vals = u.reshape(-1, 2)[self.cell]
            du, dv = self.x @ vals, self.y @ vals
        # Write C = I + B and eliminate pressure. Evaluate inverse(C)-I
        # using det(C)-1 to retain precision under small deformation.
        a, b, c = 2 * du[..., 0], 2 * dv[..., 1], du[..., 1] + dv[..., 0]
        delta = a + b + a * b - c * c
        assert a.min() > -1 and delta.min() > -1
        iz = 1 / (1 + delta)
        e = -delta * iz
        t33 = 2 * C1 + 2 * C2 * (4 + a + b + 2 * e)
        press = iz * t33
        sxx = 2 * C2 * (a - e) - e * t33 - press * ((b - delta) * iz)
        syy = 2 * C2 * (b - e) - e * t33 - press * ((a - delta) * iz)
        sxy = (2 * C2 + press * iz) * c
        return sxx, syy, sxy, float(1 + delta.min())

    def force(self, u):
        sx, sy, t, _ = self.stress(u)
        a = self.x.swapaxes(1, 2) @ (self.w[..., None] * np.stack((sx, t), -1)) + self.y.swapaxes(
            1, 2
        ) @ (self.w[..., None] * np.stack((t, sy), -1))
        return np.bincount(self.dof.ravel(), weights=a.ravel(), minlength=len(u))

    def solve(self):
        t = perf_counter()
        mat = self.tangent()
        t1 = perf_counter()
        fac = splu(
            mat, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
        )
        t2 = perf_counter()
        u = np.zeros_like(self.load)
        hist = []
        for i in range(14):
            f = self.force(u)
            r = (self.load - f)[self.free]
            hist.append(float(np.linalg.norm(r) / np.linalg.norm(self.load)))
            if hist[-1] < 3.0e-10:
                break
            u[self.free] += fac.solve(r)
        else:
            raise ValueError(f"No convergence: {hist}")
        reaction = np.linalg.norm(f.reshape(-1, 2)[self.fixed].sum(0) + [0.0, 100.0])
        assert reaction < 5.0e-6
        sx, sy, tau, m = self.stress(u, True)
        vm = np.sqrt(0.5 * (sx * sx + sy * sy + (sx - sy) ** 2) + 3 * tau * tau)
        info = dict(
            nodes=self.n,
            patch=self.affine,
            detJ=self.det,
            detC=self.stress(u)[-1],
            detC_obs=m,
            load=self.load.sum(),
            reaction=reaction,
            history=hist,
            compliance=u @ self.load,
            area=self.w.sum(),
            shared=self.shared,
            xy_error=self.xy_error,
            assembly=t1 - t,
            factor=t2 - t1,
            iterate=perf_counter() - t2,
        )
        return vm.ravel(), info


def reference(xy, p, k):
    t = perf_counter()
    a, d = Field(xy, p, k).solve()
    d["total"] = perf_counter() - t
    return a, d
