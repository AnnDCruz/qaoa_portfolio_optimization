r"""
A fast exact QAOA simulator with the same interface as QAOA in
qaoa_circuit.py (expected_energy, probabilities, sample, n_evaluations).

Why it is fast
--------------
The cost layer exp(-i gamma H) is DIAGONAL in the computational basis: it
just multiplies the amplitude of every bitstring by a phase. So instead of
applying one gate per Ising term (hundreds of gates), we compute the energy
of all 2^n bitstrings ONCE and reuse them. Only the mixer is applied qubit by
qubit. For 18 qubits this is roughly 20 times faster than the gate-by-gate
PennyLane circuit, and it gives identical probabilities
(validate_stage2_qubo.py checks that).

It is still an EXACT simulation (no approximation, no noise); it only works
up to about 22 qubits because it stores 2^n amplitudes.
"""

import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.quantum.qaoa_circuit import energy_scale


class FastQAOA:

    def __init__(self, ising, seed=0):
        self.ising = ising
        self.n = ising.n_qubits
        self.scale = energy_scale(ising)
        self.n_evaluations = 0
        self.rng = np.random.default_rng(seed)

        if self.n > 22:
            raise ValueError("FastQAOA stores 2^n amplitudes: use n <= 22.")

        n = self.n
        index = np.arange(2 ** n, dtype=np.int64)
        shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
        spins = 1.0 - 2.0 * ((index[:, None] >> shifts) & 1)   # z = 1 - 2x

        energy = spins @ np.asarray(ising.h, dtype=float)
        for (i, j), coupling in ising.J.items():
            energy += coupling * spins[:, i] * spins[:, j]

        self.energies = energy + ising.offset         # original units
        self.scaled = energy / self.scale             # (E - offset) / scale

    def _check(self, gamma, beta):
        gamma = np.asarray(gamma, dtype=float)
        beta = np.asarray(beta, dtype=float)

        if gamma.ndim != 1 or gamma.shape != beta.shape or len(gamma) < 1:
            raise ValueError(
                "gamma and beta must be 1-D arrays of the same length p >= 1."
            )

        return gamma, beta

    def probabilities(self, gamma, beta):
        gamma, beta = self._check(gamma, beta)

        psi = np.full(2 ** self.n, 2 ** (-self.n / 2), dtype=complex)

        for g, b in zip(gamma, beta):
            psi *= np.exp(-1j * g * self.scaled)            # cost layer
            c, s = np.cos(b), np.sin(b)
            for q in range(self.n):                          # mixer layer
                view = psi.reshape(2 ** q, 2, -1)
                psi = (c * view - 1j * s * view[:, ::-1, :]).reshape(-1)

        return np.abs(psi) ** 2

    def expected_energy(self, gamma, beta):
        self.n_evaluations += 1
        return float(self.probabilities(gamma, beta) @ self.energies)

    def sample(self, gamma, beta, shots):
        probabilities = self.probabilities(gamma, beta)
        indices = self.rng.choice(
            len(probabilities), size=shots,
            p=probabilities / probabilities.sum()
        )
        shifts = np.arange(self.n - 1, -1, -1, dtype=np.int64)
        return ((indices[:, None] >> shifts) & 1).astype(int)