import numpy as np


def psi_bs(w, S_0, sigma, r, div, T):
    """Characteristic function of log(S_T) under Black-Scholes."""
    m = np.log(S_0) + (r - div - 0.5 * sigma**2) * T
    return np.exp(1j * w * m - 0.5 * sigma**2 * T * w**2)


def psi_heston(w, S_0, r, div, T, k, xi, rho, theta, v_0):
    """Characteristic function of log(S_T) under Heston."""
    i = 1j
    m = np.log(S_0) + (r - div) * T
    d = np.sqrt((rho * xi * i * w - k)**2 + xi**2 * (i * w + w**2))
    c = (k - rho * xi * i * w - d) / (k - rho * xi * i * w + d)
    alpha = (k * theta / xi**2) * (
        (k - rho * xi * i * w - d) * T
        - 2 * np.log((1 - c * np.exp(-d * T)) / (1 - c))
    )
    beta = ((k - rho * xi * i * w - d) / xi**2) * (1 - np.exp(-d * T)) / (1 - c * np.exp(-d * T))
    return np.exp(alpha + beta * v_0 + i * w * m)
