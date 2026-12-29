"""Exact limit on variance reduction from polynomial control variates for a Black-Scholes call.

Writes data/hermite_limits.csv (by degree) and data/hermite_sensitivity.csv (degree 5, by strike and volatility).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

DATA = Path(__file__).resolve().parents[1] / "data"


def limits(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, degree=10):
    """Variance of the discounted payoff and naive/residual variance ratio for degrees 1..degree."""
    v = sigma * np.sqrt(T)
    k = K * np.exp(-r * T)
    d1 = (np.log(S / k) + v * v / 2) / v
    a = v - d1                                        # exercise boundary in z, equal to -d2
    price = S * norm.cdf(d1) - k * norm.cdf(-a)
    second = S * S * np.exp(v * v) * norm.cdf(2 * v - a) - 2 * S * k * norm.cdf(d1) + k * k * norm.cdf(-a)
    variance = second - price ** 2
    # b_n = c_n / sqrt(n!), h_n = He_n(a) / sqrt(n!), A_n = E[S exp(vZ - v^2/2) 1{Z>a} He_n(Z)] / sqrt(n!)
    h = [1.0, a]
    for n in range(1, degree):
        h.append((a * h[n] - np.sqrt(n) * h[n - 1]) / np.sqrt(n + 1))
    A = [S * norm.cdf(d1)]
    for n in range(1, degree):
        A.append((k * norm.pdf(a) * h[n - 1] + v * A[n - 1]) / np.sqrt(n))
    b = np.array([v * A[n - 1] / np.sqrt(n) for n in range(1, degree + 1)])
    return price, variance, variance / (variance - np.cumsum(b ** 2))


if __name__ == "__main__":
    price, variance, ratio = limits()
    z = np.linspace(-12, 12, 4_000_001)               # independent check by direct integration
    w = norm.pdf(z) * (z[1] - z[0])
    y = np.maximum(100 * np.exp(0.2 * z - 0.02) - 100 * np.exp(-0.05), 0)
    assert abs((w * y).sum() - price) < 1e-7 and abs((w * y * y).sum() - price ** 2 - variance) < 1e-5
    X = np.stack([np.polynomial.hermite_e.hermeval(z, np.eye(6)[n]) for n in range(6)])
    c = (X * w * y).sum(axis=1) / np.sqrt([1, 1, 2, 6, 24, 120])
    assert abs(variance / (variance - (c[1:] ** 2).sum()) / ratio[4] - 1) < 1e-4
    pd.DataFrame({"degree": range(1, 11), "limit": ratio}).to_csv(DATA / "hermite_limits.csv", index=False)
    rows = [(K, s, limits(K=K, sigma=s)[2][4]) for s in (0.1, 0.2, 0.4) for K in (80.0, 100.0, 120.0)]
    pd.DataFrame(rows, columns=["strike", "volatility", "limit_degree_5"]).to_csv(DATA / "hermite_sensitivity.csv", index=False)
    print(price, variance, ratio.round(1)); print(rows)
    far = limits(degree=400)[2]; print("growth exponent, degree 100 to 400:", np.log(far[399] / far[99]) / np.log(4))
