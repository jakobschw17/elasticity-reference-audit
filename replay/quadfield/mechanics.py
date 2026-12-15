"""Pressure-eliminated stress for the archived strain convention."""

import numpy as np


def stress(e, sign=-1, c1=1.863e5, c2=9.79e3, energy=False):
    """Strain components (11,22,2*12) to second Piola components."""
    a, b, c = np.moveaxis(e, -1, 0)
    x = 1 + 2 * a
    y = 1 + 2 * b
    z = 1 / (x * y - c * c)
    tr = x + y + z
    if energy:
        return c1 * (tr - 3) + 0.5 * c2 * (
            tr * tr + sign * (x * x + y * y + z * z + 2 * c * c) - 9 - 3 * sign
        )
    u = 2 * (c1 + c2 * tr)
    v = sign * (2 * c2)
    pressure = z * z * (u + v * z)
    return np.stack((u + v * x - pressure * y, u + v * y - pressure * x, c * (v + pressure)), -1)


def tangent(e, sign, law=stress):
    dx = np.eye(3) * 1.0e-20j
    return np.swapaxes(np.imag(law(e[..., None, :] + dx, sign)) * 1.0e20, -1, -2)


def matrix(s):
    return s[..., np.array([[0, 2], [2, 1]])]


def von(S):
    x = S[..., 0, 0]
    y = S[..., 1, 1]
    z = S[..., 0, 1]
    return np.sqrt(x * x + y * y - x * y + 3 * z * z)
