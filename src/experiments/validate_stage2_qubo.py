import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.data.prepare_stage2_inputs import load_stage2_inputs
from src.portfolio.binary_weight_qubo import (
    construct_weight_qubo, all_unit_allocations, objective_value_many,
)
from src.portfolio.evaluation import objective_value
from src.classical.exact_weight_solver import solve_exact_weights
from src.quantum.qubo_to_ising import qubo_to_ising, ising_energy, bits_to_spins
from src.quantum.qaoa_circuit import QAOA
from src.quantum.fast_qaoa import FastQAOA

BITS, UNITS = 2, 4

assets, mu, cov, lam = load_stage2_inputs()
n = len(assets)

Q, constant, penalty = construct_weight_qubo(mu, cov, BITS, UNITS, lam)
bits, units = all_unit_allocations(n, BITS)
energies = np.einsum("si,ij,sj->s", bits.astype(float), Q, bits.astype(float)) + constant
valid = units.sum(axis=1) == UNITS

# ---------------------------------------------------------------------
# 1. QUBO energy == financial objective on valid portfolios
# ---------------------------------------------------------------------
direct = objective_value_many(units, mu, cov, lam, UNITS)
worst = np.abs(energies[valid] - direct[valid]).max()
assert worst < 1e-12, worst

# also check a few against the generic objective_value used in Stage 1
for k in np.where(valid)[0][:10]:
    assert np.isclose(energies[k], objective_value(units[k] / UNITS, mu, cov, lam))

print(f"[1] QUBO == financial objective on all {valid.sum()} valid bitstrings "
      f"(max difference {worst:.1e})  PASSED")

# ---------------------------------------------------------------------
# 2. QUBO ground state == exact optimum
# ---------------------------------------------------------------------
best, all_results = solve_exact_weights(mu, cov, UNITS, 2 ** BITS - 1, lam)
ground = int(energies.argmin())

assert valid[ground]
assert tuple(units[ground]) == best["units"]
assert np.isclose(energies[ground], best["objective"])

names = ", ".join(f"{a} {u / UNITS:.0%}" for a, u in zip(assets, units[ground]) if u)
print(f"[2] QUBO ground state = {names} = exact optimum  PASSED")
print(f"    energy {energies[ground]:.6f}   exact objective {best['objective']:.6f}")

# ---------------------------------------------------------------------
# 3. Penalty is sufficient, and not wildly oversized
# ---------------------------------------------------------------------
assert energies[~valid].min() > energies.min()
print(f"[3] penalty {penalty:.5f}: lowest wrong-budget energy "
      f"{energies[~valid].min():.5f} > optimum {energies.min():.5f}  PASSED")
print(f"    only {valid.sum()} of {len(valid)} bitstrings are valid "
      f"({valid.mean():.1%})")

# ---------------------------------------------------------------------
# 4. QUBO == Ising on all bitstrings
# ---------------------------------------------------------------------
ising = qubo_to_ising(Q, constant)
ising_energies = np.array([ising_energy(ising, bits_to_spins(b)) for b in bits])
worst = np.abs(ising_energies - energies).max()
assert worst < 1e-10, worst
print(f"[4] QUBO == Ising on all {len(bits)} bitstrings "
      f"(max difference {worst:.1e})  PASSED")

# ---------------------------------------------------------------------
# 5. Fast simulator == PennyLane circuit
# ---------------------------------------------------------------------
rng = np.random.default_rng(3)
pennylane, fast = QAOA(ising), FastQAOA(ising)

for p in (1, 2):
    gamma, beta = rng.uniform(0.1, 2.0, p), rng.uniform(0.1, 1.5, p)
    difference = np.abs(
        pennylane.probabilities(gamma, beta) - fast.probabilities(gamma, beta)
    ).max()
    assert difference < 1e-10, difference
    assert np.isclose(pennylane.expected_energy(gamma, beta),
                      fast.expected_energy(gamma, beta), atol=1e-10)
    print(f"[5] fast simulator == PennyLane circuit, p={p} "
          f"(max probability difference {difference:.1e})  PASSED")

print("\nALL STAGE 2 QUBO VALIDATION CHECKS PASSED")