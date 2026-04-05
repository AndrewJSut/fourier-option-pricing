import numpy as np
from scipy.stats import norm
from scipy.integrate import trapezoid
from scipy.integrate import simpson


def bs_put_price(S_0, K, r, sigma, T):
    """Analytical Black-Scholes European put price."""
    d1 = (np.log(S_0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S_0 * norm.cdf(-d1)

def char_function_heston(phi, j, S, v0, tau, r, kappa, theta, xi, rho, lam):
    """
    phi   : Fourier argument (real)
    j     : 1 or 2 (selects the pricing measure)

    Returns complex value of the characteristic function for the Heston model
    """
    
    x = np.log(S)

    # Set u_j and b_j depending on j
    if j == 1:
        u = 0.5
        b = kappa + lam - rho * xi
    else:
        u = -0.5
        b = kappa + lam

    a = kappa * theta

    # Compute the discriminant d_j  (complex square root)
    d = np.sqrt((rho*xi*1j*phi - b)**2 - (xi**2)*(2*u * 1j*phi - phi**2))

    # Compute g_tilde = (b - rho*xi*i*phi - d) / (b - rho*xi*i*phi + d)
    g_tilde = (b - rho*xi*1j*phi - d) / (b - rho*xi*1j*phi + d)

    # Compute D_j
    D = (b - rho*xi*1j*phi - d) / (xi**2) * (1 - np.exp(-d * tau)) / (1 - g_tilde * np.exp(-d * tau))

    # Compute C_j
    C = r * 1j * phi * tau + (kappa * theta / xi**2) * ((b - rho * xi * 1j * phi - d) * tau - 2 * np.log((1 - g_tilde * np.exp(-d * tau)) / (1 - g_tilde)))

    # Assemble the characteristic function
    return np.exp(C + D * v0 + 1j * phi * x)

def integrand(phi, j, S, K, v0, tau, r, kappa, theta, xi, rho, lam):
    """
    Real-valued integrand for the Gil-Pelaez inversion.
    
    Returns: Re[ exp(-i*phi*ln(K)) * f_j(phi) / (i*phi) ]
    """
    f = char_function_heston(phi, j, S, v0, tau, r, kappa, theta, xi, rho, lam)

    return np.real(np.exp(-1j * phi * np.log(K)) * f / (1j * phi))

def compute_Pj(j, S, K, v0, tau, r, kappa, theta, xi, rho, lam,
               phi_max=500, n_points=50001):
    """
    Recover P_j via trapezoidal integration of the Gil-Pelaez integrand.

    P_j = 0.5 + (1/pi) * integral_0^inf integrand(phi) dphi
    """
    # Build a grid from 1e-5 to phi_max  (avoid phi=0)
    phi_grid = np.linspace(1e-5, phi_max, n_points)

    # Evaluate the integrand at every grid point
    values = np.array([integrand(phi, j, S, K, v0, tau, r, kappa, theta, xi, rho, lam) for phi in phi_grid])

    # Integrate with the simpson rule 
    integral = simpson(values, phi_grid)

    # Return 0.5 + (1/pi) * integral
    return 0.5 + (1/np.pi) * integral

def heston_call(S, K, v0, tau, r, kappa, theta, xi, rho, lam=0.0):
    """
    European call price under Heston
    """
    P1 = compute_Pj(1, S, K, v0, tau, r, kappa, theta, xi, rho, lam)
    P2 = compute_Pj(2, S, K, v0, tau, r, kappa, theta, xi, rho, lam)

    price = S * P1 - K * np.exp(-r * tau) * P2

    return price, P1, P2

def heston_put(S, K, v0, tau, r, kappa, theta, xi, rho, lam=0.0):
    """
    European put price under Heston
    """
    P1 = compute_Pj(1, S, K, v0, tau, r, kappa, theta, xi, rho, lam)
    P2 = compute_Pj(2, S, K, v0, tau, r, kappa, theta, xi, rho, lam)

    price = K * np.exp(-r * tau) * (1 - P2) - S * (1 - P1)

    return price, P1, P2

def heston_cumulants(S_0, r, tau, kappa, theta, xi, rho, v_0):
    c1 = r * tau + (v_0 - theta) * (1 - np.exp(-kappa * tau)) / (2 * kappa) - theta * tau / 2

    c2 = (1 / (8 * kappa**3)) * (
        xi * tau * kappa * np.exp(-kappa * tau) * (v_0 - theta) * (8 * kappa * rho - 4 * xi)
        + kappa * rho * xi * (1 - np.exp(-kappa * tau)) * (16 * theta - 8 * v_0)
        + 2 * theta * kappa * tau * (4 * kappa + xi**2 - 4 * rho * kappa * xi)  # ← sign here
        + xi**2 * (
            (1 - np.exp(-2 * kappa * tau)) * (v_0 - theta)
            + theta * tau * (xi**2 - 4 * rho * kappa * xi + 4 * kappa**2)  # ← and here
        )
    )
    return c1, c2

