import numpy as np
import pytest

from cos_pricer import fourier_price, psi_bs, psi_heston
from cos_pricer import g_0_underlying, g_n_underlying, g_0_put, g_n_put
from cos_pricer.analytical import bs_put_price


# Shared parameters
S_0 = 100
K = 100
r = 0.01
T = 1.0
sigma = 0.20
a, b = -8, 8

# Heston parameters
k = 0.1
xi = 0.8
rho = -0.4
theta = 0.7
v_0 = 0.2**2


def _price_underlying_bs(M):
    return fourier_price(
        M=M, a=a, b=b, r=r, T=T,
        g_0_func=g_0_underlying,
        g_n_func=g_n_underlying,
        psi_func=psi_bs,
        g_0_params={"a": a, "b": b},
        g_n_params={"a": a, "b": b},
        psi_params={"S_0": S_0, "sigma": sigma, "r": r, "div": 0, "T": T},
    )


def _price_put_bs(M):
    return fourier_price(
        M=M, a=a, b=b, r=r, T=T,
        g_0_func=g_0_put,
        g_n_func=g_n_put,
        psi_func=psi_bs,
        g_0_params={"a": a, "K": K},
        g_n_params={"a": a, "b": b, "K": K},
        psi_params={"S_0": S_0, "sigma": sigma, "r": r, "div": 0, "T": T},
    )


def _price_put_heston(M):
    return fourier_price(
        M=M, a=a, b=b, r=r, T=T,
        g_0_func=g_0_put,
        g_n_func=g_n_put,
        psi_func=psi_heston,
        g_0_params={"a": a, "K": K},
        g_n_params={"a": a, "b": b, "K": K},
        psi_params={
            "S_0": S_0, "r": r, "div": 0, "T": T,
            "k": k, "xi": xi, "rho": rho, "theta": theta, "v_0": v_0,
        },
    )


class TestUnderlyingPayoff:
    """Pricing a claim that pays S_T should return S_0."""

    def test_converges_to_spot(self):
        price = _price_underlying_bs(M=800)
        assert abs(price - S_0) < 1e-4

    def test_error_decreases_with_M(self):
        errors = [abs(_price_underlying_bs(M) - S_0) for M in [50, 200, 800]]
        assert errors == sorted(errors, reverse=True)


class TestBSPut:
    """Fourier put price should match analytical BS put."""

    def test_matches_analytical(self):
        analytical = bs_put_price(S_0, K, r, sigma, T)
        fourier = _price_put_bs(M=200)
        assert abs(fourier - analytical) < 0.01

    def test_tight_convergence(self):
        analytical = bs_put_price(S_0, K, r, sigma, T)
        fourier = _price_put_bs(M=3200)
        assert abs(fourier - analytical) < 1e-6


class TestHestonPut:
    """Heston put should converge as M increases."""

    def test_convergence(self):
        prices = [_price_put_heston(M) for M in [200, 800, 3200]]
        # successive differences should shrink
        diffs = [abs(prices[i+1] - prices[i]) for i in range(len(prices) - 1)]
        assert diffs[-1] < diffs[0]

    def test_positive_price(self):
        price = _price_put_heston(M=200)
        assert price > 0
