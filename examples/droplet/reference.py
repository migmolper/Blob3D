"""Radial equilibrium of the Cahn-Hilliard energy in a closed container.

Solves  W'(rho)/eps - eps Lap(rho) = lambda  in r < R_wall with rho'(R_wall) = 0
and prescribed mass: finite volumes and Newton on (rho, lambda).
"""
import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import spsolve

N_OPEN = {"slab": 1, "cylinder": 2, "sphere": 3}


def equilibrium(geometry, eps, size, wall, n=2000):
    """Profile with the mass of the sharp drop (rho = 1 in r < size)."""
    d = N_OPEN[geometry]
    f = np.linspace(0.0, wall, n + 1)
    r = 0.5 * (f[1:] + f[:-1])
    h = wall / n
    vol = np.diff(f ** d) / d
    area = f[1:-1] ** (d - 1) / h
    main = np.zeros(n)
    main[:-1] += area
    main[1:] += area
    stiff = diags([-area, main, -area], [-1, 0, 1])
    mass = size ** d / d
    rho = 0.5 * (1.0 - np.tanh((r - size) / (2.0 * np.sqrt(2.0) * eps)))
    rho *= mass / np.sum(vol * rho)
    lam = (d - 1) / size / (6.0 * np.sqrt(2.0))
    for _ in range(100):
        dW = rho * (rho - 1.0) * (rho - 0.5)
        ddW = 3.0 * rho ** 2 - 3.0 * rho + 0.5
        res = np.append(vol * (dW / eps - lam) + eps * (stiff @ rho),
                        mass - np.sum(vol * rho))
        jac = bmat([[eps * stiff + diags(vol * ddW / eps),
                     csr_matrix(-vol[:, None])],
                    [csr_matrix(-vol[None, :]), None]], format="csc")
        step = spsolve(jac, -res)
        step *= min(1.0, 0.2 / np.abs(step[:-1]).max())
        rho += step[:-1]
        lam += step[-1]
        if np.abs(step).max() < 1e-10:
            return r, rho, lam
    raise RuntimeError("Newton did not converge")
