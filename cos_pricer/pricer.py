import numpy as np

def fourier_price(M, a, b, r, T, g_0_func, g_n_func, psi_func,
                  g_0_params=None, g_n_params=None, psi_params=None):
    """
    Generic Fourier pricing function for European-style claims.

    Parameters
    ----------
    M : int
        Number of Fourier terms.
    a, b : float
        Truncation interval in log-price space.
    r, T : float
        Risk-free rate and maturity, used for discounting.
    g_0_func : callable
        Function returning the zero-frequency Fourier coefficient.
    g_n_func : callable
        Function returning the nth Fourier coefficient.
    psi_func : callable
        Characteristic function of log(S_T).
    g_0_params, g_n_params, psi_params : dict, optional
        Keyword arguments passed to the corresponding functions.
    """
    g_0_params = {} if g_0_params is None else g_0_params
    g_n_params = {} if g_n_params is None else g_n_params
    psi_params = {} if psi_params is None else psi_params

    discount = np.exp(-r * T) / (b - a)
    total = g_0_func(**g_0_params)

    for n in range(1, M + 1):
        h = n * np.pi / (b - a)
        psi_val = psi_func(w=h, **psi_params)
        g_n_val = g_n_func(n=n, **g_n_params)
        total += 2 * psi_val * g_n_val * np.exp(-1j * a * h)

    return discount * np.real(total)
