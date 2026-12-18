"""Bare overdamped phi^4 model in rescaled time, with periodic boundaries."""
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d


def energy(phi, h):
    return h * np.sum(0.5 * ((np.roll(phi, -1) - phi) / h)**2
                      + 0.25 * (phi**2 - 1)**2)


def drift(phi, h):
    return (np.roll(phi, -1) + np.roll(phi, 1) - 2 * phi) / h**2 + phi - phi*phi*phi


def step(phi, h, dt, beta, rng):
    # The normalization is for independent Brownian motions on lattice sites.
    return phi + dt * drift(phi, h) + np.sqrt(2 * dt / (beta * h)) * rng.standard_normal(phi.shape)


def smooth(phi, h, sigma):
    return gaussian_filter1d(phi, sigma / h, mode="wrap") if sigma > 0 else phi.copy()


def crossings(phi, h):
    """Map grid-cell index to (interpolated crossing coordinate, orientation)."""
    a = phi >= 0
    cells = np.flatnonzero(a != np.roll(a, -1))
    n = len(phi)
    ans = {}
    for i in cells:
        j = (i + 1) % n
        x = ((i + phi[i] / (phi[i] - phi[j])) * h) % (n * h)
        ans[int(i)] = (float(x), 1 if a[j] else -1)
    return ans


def lattice_reference(beta, h, dphi=.01, bound=3.0):
    """Infinite-chain, finite-h transfer integral, independent of time stepping.

    Quadrature for the symmetric kernel exp(-beta*((v-u)^2/(2h)
       + h*(V(u)+V(v))/2)); eigenvalue ratio fixes correlation length.
    """
    u = np.linspace(-bound, bound, round(2 * bound / dphi) + 1)
    w = np.full(len(u), u[1]-u[0])
    w[[0,-1]] *= .5
    V = .25 * (u*u-1)**2
    K = np.exp(-beta * ((u[:, None]-u[None,:])**2/(2*h)
                         + h*(V[:,None]+V[None,:])/2))
    K *= np.sqrt(w[:,None] * w[None,:])
    ev, vec = eigh(K, subset_by_index=[len(u)-2,len(u)-1])
    return float(np.dot(vec[:,-1]**2, u*u)), float(h/np.log(ev[-1]/ev[-2]))


def continuum_reference(beta, dphi=.005, bound=3.0):
    """Finite-difference Schrödinger transfer Hamiltonian, Dirichlet endpoints."""
    from scipy.linalg import eigh_tridiagonal
    u = np.linspace(-bound, bound, round(2*bound/dphi)+1)[1:-1]
    h = u[1]-u[0]
    diag = 1/(beta*h)**2 + .25*(u*u-1)**2
    off = np.full(len(u)-1,-.5/(beta*h)**2)
    ev, vec = eigh_tridiagonal(diag,off,select="i",select_range=(0,1))
    return float(np.dot(vec[:,0]**2,u*u)),float(1/(beta*(ev[1]-ev[0])))


def evolve(phi, noise, h, dt, beta):
    """Use the same stencil as step, recycling buffers for a batch of increments."""
    noise *= np.sqrt(2.0 * dt / (beta * h))
    lap = np.empty_like(phi)
    cubic = np.empty_like(phi)
    inv_h2 = 1.0 / (h * h)
    for z in noise:
        np.add(phi[:-2], phi[2:], out=lap[1:-1])
        lap[0] = phi[-1] + phi[1]
        lap[-1] = phi[-2] + phi[0]
        lap -= 2 * phi
        lap *= inv_h2
        lap += phi
        np.multiply(phi, phi, out=cubic)
        cubic *= phi
        lap -= cubic
        lap *= dt
        phi += lap
        phi += z
