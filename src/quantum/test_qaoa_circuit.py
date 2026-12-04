import sys
from itertools import product
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.portfolio.qubo import qubo_energy
from src.quantum.qaoa_circuit import QAOA, build_synthetic_problem

problem = build_synthetic_problem()
Q, constant = problem["Q"], problem["constant"]
qaoa = QAOA(problem["ising"])
n = qaoa.n

bitstrings = [np.array(b) for b in product([0, 1], repeat=n)]
qubo_energies = np.array([qubo_energy(Q, constant, x) for x in bitstrings])


# --------------------------------------------------
# Test 1: qubit count
# --------------------------------------------------
assert n == 6
print("Qubit count:", n)
print("Qubit count test: PASSED")


# --------------------------------------------------
# Test 2: zero parameters = uniform superposition
#   H on every qubit, nothing else  ->  every bitstring has probability 1/64
#   and the mean energy is the mean QUBO energy over all 64 bitstrings
#   (which equals the Ising offset).
# --------------------------------------------------
probs0 = qaoa.probabilities([0.0], [0.0])
assert np.allclose(probs0, 1 / 2 ** n)
assert np.isclose(qaoa.expected_energy([0.0], [0.0]), qubo_energies.mean())
assert np.isclose(qubo_energies.mean(), problem["ising"].offset)
print("Zero-parameter test (uniform state, mean energy = offset): PASSED")


# --------------------------------------------------
# Test 3: <H> from the Hamiltonian == sum_x P(x) * QUBO energy(x)
#   This ties together the circuit, the Ising coefficients and the QUBO.
# --------------------------------------------------
rng = np.random.default_rng(5)
for p in (1, 2, 3):
    gamma = rng.uniform(0.1, 2.0, p)
    beta = rng.uniform(0.1, 1.5, p)

    from_hamiltonian = qaoa.expected_energy(gamma, beta)
    from_probabilities = float(qaoa.probabilities(gamma, beta) @ qubo_energies)

    assert np.isclose(from_hamiltonian, from_probabilities, atol=1e-10)

print("Expected energy == sum of P(x) * QUBO energy(x), p = 1, 2, 3: PASSED")


# --------------------------------------------------
# Test 4: independent reference simulation in plain numpy
#   Applies the phase exp(-i gamma E~(x)) to every bitstring, then the mixer
#   exp(-i beta X) qubit by qubit. No PennyLane gates involved.
# --------------------------------------------------
def reference_probabilities(gamma, beta):
    scaled = (qubo_energies - problem["ising"].offset) / qaoa.scale
    psi = np.full(2 ** n, 1 / np.sqrt(2 ** n), dtype=complex)

    for g, b in zip(gamma, beta):
        psi = psi * np.exp(-1j * g * scaled)
        for q in range(n):
            view = psi.reshape(2 ** q, 2, -1)
            psi = (np.cos(b) * view
                   - 1j * np.sin(b) * view[:, ::-1, :]).reshape(-1)

    return np.abs(psi) ** 2


for p in (1, 2):
    gamma = rng.uniform(0.1, 2.0, p)
    beta = rng.uniform(0.1, 1.5, p)
    difference = np.abs(
        qaoa.probabilities(gamma, beta) - reference_probabilities(gamma, beta)
    ).max()
    assert difference < 1e-10, difference

print("PennyLane circuit == independent numpy simulation: PASSED")


# --------------------------------------------------
# Test 5: sampling follows the exact probabilities
# --------------------------------------------------
gamma, beta = [0.9], [0.4]
exact = qaoa.probabilities(gamma, beta)
shots = 20000
samples = qaoa.sample(gamma, beta, shots)
assert samples.shape == (shots, n)

indices = samples @ (2 ** np.arange(n - 1, -1, -1))   # wire 0 = leftmost bit
frequency = np.bincount(indices, minlength=2 ** n) / shots
assert np.abs(frequency - exact).max() < 0.02

print("Sampled frequencies match exact probabilities: PASSED")


# --------------------------------------------------
# Test 6: parameter validation
# --------------------------------------------------
for bad_gamma, bad_beta in [([0.05, 0.10], [0.10]), ([], [])]:
    try:
        qaoa.expected_energy(bad_gamma, bad_beta)
        raise AssertionError("Invalid parameter lengths were accepted.")
    except ValueError:
        pass

print("Parameter validation: PASSED")

print("\nALL QAOA CIRCUIT TESTS PASSED")