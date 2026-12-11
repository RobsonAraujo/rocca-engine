"""Hybrid risk model: EWMA vols + long-window correlations shrunk toward the average correlation."""
import numpy as np
from engine import portfolio_model as pm

rng = np.random.default_rng(0)
N, T = 12, 900
f = rng.normal(0, 0.01, T)                                        # common factor: avg corr ~0.5
R = np.outer(f, np.ones(N)) + rng.normal(0, 0.01, (T, N)) * np.linspace(0.5, 2, N)
C = np.cov(R.T, ddof=1)
sd = np.sqrt(np.diag(C))
rbar = lambda M: ((M / np.outer(np.sqrt(np.diag(M)), np.sqrt(np.diag(M)))).sum() - len(M)) / (len(M) * (len(M) - 1))

S = pm.shrink_to_constant_correlation(C, 0.3)
assert np.allclose(np.sqrt(np.diag(S)), sd), "volatilities unchanged"
assert abs(rbar(S) - rbar(C)) < 1e-12, "average correlation unchanged"
assert np.linalg.eigvalsh(S).min() > -1e-14, "positive semi-definite"

# equal-weight portfolio risk: shrinking toward ZERO understates it; constant-corr target does not
w = np.ones(N) / N
v_true = np.sqrt(w @ C @ w)
v_zero = np.sqrt(w @ pm.shrink_to_diagonal(C, 0.3) @ w)
v_cc = np.sqrt(w @ S @ w)
print(f"EW portfolio vol: sample {v_true:.4f} | shrink-to-zero {v_zero:.4f} | constant-corr {v_cc:.4f}")
assert v_zero < 0.9 * v_true and abs(v_cc - v_true) / v_true < 0.02

H = pm.hybrid_covariance(R, 60, 756, 0.3)
assert np.linalg.eigvalsh(H).min() > -1e-14
E = pm.ewma_covariance(R, 60)
assert np.allclose(np.diag(H), np.diag(E)), "hybrid keeps the EWMA volatilities"
print("\nALL RISK-MODEL CHECKS PASSED")
