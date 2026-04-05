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
    """Zero-frequency coefficient for put payoff."""
    return K * (np.log(K) - a) - (K - np.exp(a))

def g_n_put(n, a, b, K):
    """Nth Fourier cosine coefficient for put payoff."""
    h_n = n * np.pi / (b - a)
    upper = K * (np.cos(h_n * (np.log(K) - a)) + h_n * np.sin(h_n * (np.log(K) - a))) / (1 + h_n**2)  # e^z term at ln(K) → K
    lower = np.exp(a) * (1) / (1 + h_n**2)                                                              # e^z term at a, cos(0)=1, sin(0)=0
    stock = upper - lower
    strike = (K / h_n) * np.sin(h_n * (np.log(K) - a))
    return strike - stock