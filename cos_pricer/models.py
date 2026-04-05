import numpy as np


def psi_bs(w, S_0, sigma, r, div, T):
    """Characteristic function of log(S_T) under Black-Scholes."""
    m = np.log(S_0) + (r - div - 0.5 * sigma**2) * T
    return np.exp(1j * w * m - 0.5 * sigma**2 * T * w**2)


def psi_heston(w, S_0, r, div, T, kappa, xi, rho, theta, v_0):
    i = 1j
    d = np.sqrt((rho * xi * i * w - kappa)**2 + xi**2 * (i * w + w**2))
    c = (kappa - rho * xi * i * w - d) / (kappa - rho * xi * i * w + d)
    alpha = (kappa * theta / xi**2) * (
        (kappa - rho * xi * i * w - d) * T
        - 2 * np.log((1 - c * np.exp(-d * T)) / (1 - c))
    )
    beta = ((kappa - rho * xi * i * w - d) / xi**2) * (1 - np.exp(-d * T)) / (1 - c * np.exp(-d * T))
    return np.exp(alpha + beta * v_0 + i * w * np.log(S_0) + i * w * (r - div) * T)
