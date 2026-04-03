import numpy as np


# --- Underlying payoff: F(T, e^z) = e^z ---

def g_0_underlying(a, b):
    """Zero-frequency coefficient for payoff F(T, e^z) = e^z."""
    return np.exp(b) - np.exp(a)


def g_n_underlying(n, a, b):
    """Nth Fourier coefficient for payoff F(T, e^z) = e^z."""
    h = n * np.pi * 1j
    return (b - a) * np.exp(a) * np.real((np.exp(b - a + h) - 1) / (b - a + h))


# --- Put payoff: F(T, e^z) = max(K - e^z, 0) ---

def g_0_put(a, K):
    """Zero-frequency coefficient for payoff F(T, e^z) = max(K - e^z, 0)."""
    return K * (np.log(K) - a - 1) + np.exp(a)


def g_n_put(n, a, b, K):
    """Nth Fourier coefficient for put payoff: F(T, e^z) = max(K - e^z, 0)."""
    h_n = n * np.pi / (b - a)
    return (np.exp(a) - (K / h_n) * np.sin(h_n * (a - np.log(K))) - K * np.cos(h_n * (a - np.log(K)))) / (1 + h_n**2)
