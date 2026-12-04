import sys
from itertools import product
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from data.raw.synthetic_data import (
    assets, expected_returns, covariance_matrix, K, risk_aversion
)
from src.portfolio.qubo import construct_qubo, qubo_energy, calibrate_penalty
from src.portfolio.evaluation import objective_value, equal_weights
from src.classical.exact_solver import solve_exact

n = len(assets)
all_bitstrings = [np.array(b) for b in product([0, 1], repeat=n)]
best, results = solve_exact(
    assets, expected_returns, covariance_matrix, K, risk_aversion
)
best_selection = tuple(best["selection"])


Q, constant, penalty = construct_qubo(
    expected_returns, covariance_matrix, K, risk_aversion
)

max_error = 0.0
for x in all_bitstrings:
    if x.sum() == K:
        direct = objective_value(
            equal_weights(x), expected_returns, covariance_matrix,
            risk_aversion
        )
        max_error = max(max_error, abs(qubo_energy(Q, constant, x) - direct))

assert max_error < 1e-12, max_error
print(f"[1] QUBO energy == financial objective on all valid portfolios "
      f"(max difference {max_error:.1e})  PASSED")

energies = np.array([qubo_energy(Q, constant, x) for x in all_bitstrings])
ground = all_bitstrings[int(energies.argmin())]

assert tuple(ground) == best_selection
wrong = np.array([x.sum() != K for x in all_bitstrings])
assert energies[wrong].min() > energies.min()

print(f"[2] QUBO ground state = {[assets[i] for i in range(n) if ground[i]]} "
      f"= classical optimum  PASSED")
print(f"    calibrated penalty = {penalty:.5f}; lowest WRONG-count energy "
      f"{energies[wrong].min():.5f} > optimum {energies.min():.5f}")

p_min = calibrate_penalty(expected_returns, covariance_matrix, K,
                          risk_aversion, margin=1.0)

print(f"\n[3] PENALTY EXPERIMENT (minimum sufficient penalty = {p_min:.5f})")
print("    gap ratio = (2nd-best valid energy - best) / (max energy - min energy)")
print("    A small gap ratio means the penalty drowns out the finance.\n")
print(f"    {'penalty':>9s}  {'setting':>16s}  {'ground state':26s}  "
      f"{'correct?':8s}  {'gap ratio':>9s}")

for label, value in [
    ("0", 0.0),
    ("0.5 x min", 0.5 * p_min),
    ("0.9 x min", 0.9 * p_min),
    ("1.05 x min", 1.05 * p_min),
    ("old default 0.05", 0.05),
    ("1.0", 1.0),
    ("10.0", 10.0),
]:
    Qp, cp, _ = construct_qubo(
        expected_returns, covariance_matrix, K, risk_aversion,
        penalty_A=value
    )
    e = np.array([qubo_energy(Qp, cp, x) for x in all_bitstrings])
    g = all_bitstrings[int(e.argmin())]
    correct = tuple(g) == best_selection
    valid_e = np.sort(e[~wrong])
    ratio = (valid_e[1] - valid_e[0]) / (e.max() - e.min())
    names = ",".join(assets[i] for i in range(n) if g[i]) or "(nothing)"
    print(f"    {value:9.4f}  {label:>16s}  {names:26s}  "
          f"{'yes' if correct else 'NO':8s}  {ratio:9.4f}")

print("\nALL STAGE 1 QUBO VALIDATION CHECKS PASSED")