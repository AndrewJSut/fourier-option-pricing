# Spectral Methods for European Option Pricing

European option pricing using the Fourier-cosine (COS) expansion method.

This repository provides a small pricing toolkit for European-style claims in
models with known characteristic functions. The final results is a modular function
`cos_pricer.fourier_price`, which combines:

- payoff Fourier coefficients from `cos_pricer.payoffs`
- model characteristic functions from `cos_pricer.models`
- analytical Black-Scholes benchmarks from `cos_pricer.analytical`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Price a European put under Black-Scholes:

```python
import numpy as np

from cos_pricer.analytical import bs_put_price
from cos_pricer.models import psi_bs
from cos_pricer.payoffs import g_0_put, g_n_put
from cos_pricer.pricer import fourier_price

S_0 = 100.0
K = 100.0
r = 0.05
div = 0.0
sigma = 0.2
T = 1.0

M = 256
a = np.log(S_0) - 10 * sigma * np.sqrt(T)
b = np.log(S_0) + 10 * sigma * np.sqrt(T)

cos_price = fourier_price(
    M=M,
    a=a,
    b=b,
    r=r,
    T=T,
    g_0_func=g_0_put,
    g_n_func=g_n_put,
    psi_func=psi_bs,
    g_0_params={"a": a, "K": K},
    g_n_params={"a": a, "b": b, "K": K},
    psi_params={"S_0": S_0, "sigma": sigma, "r": r, "div": div, "T": T},
)

bs_price = bs_put_price(S_0=S_0, K=K, r=r, sigma=sigma, T=T)

print(f"COS put price: {cos_price:.6f}")
print(f"BS put price:  {bs_price:.6f}")
```

Price a European put under Heston:

```python
from cos_pricer.models import psi_heston
from cos_pricer.payoffs import g_0_underlying, g_n_underlying
from cos_pricer.pricer import fourier_price

price = fourier_price(
    M=256,
    a=3.0,
    b=7.0,
    r=0.03,
    T=1.0,
    g_0_func=g_0_put,
    g_n_func=g_n_put,
    psi_func=psi_heston,
    g_0_params={"a": 3.0, "b": 7.0},
    g_n_params={"a": 3.0, "b": 7.0},
    psi_params={
        "S_0": 100.0,
        "r": 0.03,
        "div": 0.0,
        "T": 1.0,
        "k": 2.0,
        "xi": 0.3,
        "rho": -0.7,
        "theta": 0.04,
        "v_0": 0.04,
    },
)
```

## Detailed walk through:

Validation, checks and convergence experiments in
`notebooks/test_fourier_methods.ipynb`.
