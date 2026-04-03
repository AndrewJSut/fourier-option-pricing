import numpy as np
from scipy.stats import norm


def bs_put_price(S_0, K, r, sigma, T):
    """Analytical Black-Scholes European put price."""
    d1 = (np.log(S_0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S_0 * norm.cdf(-d1)
