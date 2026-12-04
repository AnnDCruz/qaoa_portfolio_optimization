import sys
from itertools import product
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from data.raw.synthetic_data import (
    assets, expected_returns, covariance_matrix, K, risk_aversion
)
from src.portfolio.qubo import construct_qubo, qubo_energy
from src.classical.exact_solver import solve_exact
from src.quantum.qubo_to_ising import qubo_to_ising, ising_energy, bits_to_spins

Q_small = np.array([[-1.0, 1.5],
                    [1.5, -2.0]])
small = qubo_to_ising(Q_small, 0.0)

assert np.allclose(small.h, [-0.25, 0.25])
assert np.isclose(small.J[(0, 1)], 0.75)
assert np.isclose(small.offset, -0.75)

for x in product([0, 1], repeat=2):
    x = np.array(x)
    assert np.isclose(qubo_energy(Q_small, 0.0, x),
                      ising_energy(small, bits_to_spins(x)))

print("[0] Two-stock worked example: h = [-0.25, 0.25], J = 0.75, "
      "offset = -0.75, all 4 energies match  PASSED")

Q, constant, penalty = construct_qubo(
    expected_returns, covariance_matrix, K, risk_aversion
)
ising = qubo_to_ising(Q, constant)

n = len(assets)
bitstrings = [np.array(b) for b in product([0, 1], repeat=n)]

qubo_e = np.array([qubo_energy(Q, constant, x) for x in bitstrings])
ising_e = np.array([ising_energy(ising, bits_to_spins(x)) for x in bitstrings])

max_diff = np.abs(qubo_e - ising_e).max()
assert max_diff < 1e-12, max_diff

print(f"[1] QUBO energy == Ising energy on all {len(bitstrings)} bitstrings "
      f"(max difference {max_diff:.1e})  PASSED")
print(f"    {ising.n_qubits} qubits, {len(ising.h)} h terms, "
      f"{len(ising.J)} J terms")

best, _ = solve_exact(
    assets, expected_returns, covariance_matrix, K, risk_aversion
)
ground = bitstrings[int(ising_e.argmin())]

assert tuple(ground) == tuple(best["selection"])
assert int(ising_e.argmin()) == int(qubo_e.argmin())

names = [assets[i] for i in range(n) if ground[i]]
print(f"[2] Ising ground state = {names} = classical optimum  PASSED")
print(f"    ground-state energy {ising_e.min():.6f} "
      f"(classical objective {best['objective']:.6f})")

print("\nALL STAGE 1 ISING VALIDATION CHECKS PASSED")