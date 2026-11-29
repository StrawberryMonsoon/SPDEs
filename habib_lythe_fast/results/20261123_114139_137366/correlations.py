"""Correlation measurements and explicit, heuristic stationarity checks."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Window:
    begin: float
    end: float
    distance: np.ndarray
    spatial: np.ndarray
    lag: np.ndarray
    temporal: np.ndarray
    rho: float
    temperature: float
    mean_phi: float
    phi_squared: float


def spatial_products(phi, offsets):
    """Periodic average phi(x)*phi(x+r), with NO per-snapshot demeaning."""
    spectrum = np.fft.rfft(phi)
    return np.fft.irfft(abs(spectrum)**2, n=len(phi))[offsets] / len(phi)


def temporal_products(fields):
    """Average over probes and all available origins; time is NOT periodic.

    The symmetric potential's ensemble mean is zero. Subtracting a separate
    mean at each probe/window could falsely make a frozen domain decorrelate.
    Zero padding prevents end-to-start wraparound. Use lags up to half a window.
    """
    count = len(fields)
    size = 1 << (2 * count - 1).bit_length()
    spectrum = np.fft.rfft(fields, n=size, axis=0)
    products = np.fft.irfft(np.sum(abs(spectrum)**2, axis=1), n=size)[:count]
    products /= np.arange(count, 0, -1) * fields.shape[1]
    return products[:count // 2 + 1]


def describe(begin, end, fields, spatial, trace, means, distances, interval, length):
    if len(fields) < 8:
        raise ValueError("A correlation window needs at least eight snapshots.")
    g = np.mean(spatial, axis=0)
    c = temporal_products(np.asarray(fields))
    if g[0] <= 0 or c[0] <= 0:
        raise ValueError("Zero field variance: correlations cannot be normalized.")
    return Window(begin, end, distances, g / g[0],
                  interval * np.arange(len(c)), c / c[0],
                  float(np.mean(trace[:, 1]) / (2 * length)),
                  float(np.mean(trace[:, 2])), float(np.mean(means)), float(g[0]))


def relative_change(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def tail(curve):
    return float(np.max(np.abs(curve[max(1, int(0.8 * len(curve))):])))


def crossing(axis, curve):
    """First 1/e crossing; a descriptive scale, not an exponential fit."""
    hits = np.flatnonzero(curve <= np.exp(-1))
    if not len(hits):
        return float("nan")
    j = int(hits[0])
    if j == 0:
        return float(axis[0])
    weight = (curve[j-1] - np.exp(-1)) / (curve[j-1] - curve[j])
    return float(axis[j-1] + weight * (axis[j] - axis[j-1]))


def compare(a, b, limits, beta, length, require_decay=True):
    # Compare the same physical lags even if the adaptive windows differ.
    lags = np.linspace(0, min(a.lag[-1], b.lag[-1]), 65)
    errors = {
        "spatial_change": float(np.max(abs(a.spatial - b.spatial))),
        "temporal_change": float(np.max(abs(np.interp(lags, a.lag, a.temporal)
                                             - np.interp(lags, b.lag, b.temporal)))),
        "density_change": relative_change(a.rho, b.rho),
        "field_power_change": relative_change(a.phi_squared, b.phi_squared),
        "field_mean_change": abs(a.mean_phi - b.mean_phi),
        "temperature_error": max(abs(beta*a.temperature-1), abs(beta*b.temperature-1)),
        "field_mean_size": max(abs(a.mean_phi), abs(b.mean_phi)),
        "spatial_tail": max(tail(a.spatial), tail(b.spatial)),
    }
    if require_decay:
        errors["temporal_tail"] = max(tail(a.temporal), tail(b.temporal))
    reasons = [key for key, value in errors.items() if not np.isfinite(value) or value > limits[key]]
    if 2 * length * min(a.rho, b.rho) < limits["minimum_walls"]:
        reasons.append("too_few_walls")
    return reasons, errors
