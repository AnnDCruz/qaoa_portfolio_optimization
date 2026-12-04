import sys
from pathlib import Path

import numpy as np
import pennylane as qml

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.quantum.qubo_to_ising import IsingModel, qubo_to_ising



def energy_scale(ising):

    return float(np.sqrt(np.sum(ising.h ** 2)
                         + sum(v ** 2 for v in ising.J.values())))



class QAOA:

    def __init__(self, ising):
        self.ising = ising
        self.n = ising.n_qubits
        self.scale = energy_scale(ising)

        # rescaled coefficients actually used in the circuit
        self.h = np.asarray(ising.h, dtype=float) / self.scale
        self.J = {pair: v / self.scale for pair, v in ising.J.items()}

        terms = [(float(self.h[i]), qml.Z(i)) for i in range(self.n)]
        terms += [(float(v), qml.Z(i) @ qml.Z(j))
                  for (i, j), v in self.J.items()]
        self.cost_operator = qml.dot(
            [c for c, _ in terms], [o for _, o in terms]
        )

        self.device = qml.device("default.qubit", wires=self.n, seed=0)
        self.n_evaluations = 0

    # ---- helpers ------------------------------------------------
    def _check(self, gamma, beta):
        gamma = np.asarray(gamma, dtype=float)
        beta = np.asarray(beta, dtype=float)

        if gamma.ndim != 1 or gamma.shape != beta.shape or len(gamma) < 1:
            raise ValueError(
                "gamma and beta must be 1-D arrays of the same length p >= 1."
            )

        return gamma, beta

    def _apply_circuit(self, gamma, beta):
        for i in range(self.n):
            qml.Hadamard(wires=i)                      # |+>^n

        for g, b in zip(gamma, beta):
            for i in range(self.n):                    # cost: single-qubit
                qml.RZ(2 * g * self.h[i], wires=i)
            for (i, j), coupling in self.J.items():    # cost: pairs
                qml.IsingZZ(2 * g * coupling, wires=[i, j])
            for i in range(self.n):                    # mixer
                qml.RX(2 * b, wires=i)

    # ---- outputs ------------------------------------------------
    def expected_energy(self, gamma, beta):
        """<H> in the ORIGINAL energy units (offset and scale restored)."""
        gamma, beta = self._check(gamma, beta)

        @qml.qnode(self.device)
        def circuit():
            self._apply_circuit(gamma, beta)
            return qml.expval(self.cost_operator)

        self.n_evaluations += 1
        return float(circuit()) * self.scale + self.ising.offset

    def probabilities(self, gamma, beta):
        """Exact probability of each of the 2^n bitstrings (wire 0 first)."""
        gamma, beta = self._check(gamma, beta)

        @qml.qnode(self.device)
        def circuit():
            self._apply_circuit(gamma, beta)
            return qml.probs(wires=range(self.n))

        return np.asarray(circuit())

    def sample(self, gamma, beta, shots):
        """
        Measure all qubits `shots` times, like a real quantum computer.
        Returns an array (shots, n) of 0/1 values; column i = qubit i.
        """
        gamma, beta = self._check(gamma, beta)

        @qml.qnode(self.device)
        def circuit():
            self._apply_circuit(gamma, beta)
            return qml.sample(wires=range(self.n))

        return np.asarray(qml.set_shots(circuit, shots=shots)())


def build_synthetic_problem():
    """Synthetic data -> QUBO -> Ising, bundled with everything else."""
    from data.raw.synthetic_data import (
        assets, expected_returns, covariance_matrix, K, risk_aversion
    )
    from src.portfolio.qubo import construct_qubo

    Q, constant, penalty = construct_qubo(
        expected_returns, covariance_matrix, K, risk_aversion
    )

    return {
        "assets": assets,
        "expected_returns": expected_returns,
        "covariance_matrix": covariance_matrix,
        "K": K,
        "risk_aversion": risk_aversion,
        "Q": Q,
        "constant": constant,
        "penalty": penalty,
        "ising": qubo_to_ising(Q, constant),
    }


if __name__ == "__main__":

    problem = build_synthetic_problem()
    qaoa = QAOA(problem["ising"])

    print("Assets:", problem["assets"])
    print("Number of qubits:", qaoa.n)
    print("Number of Ising interactions:", len(qaoa.J))
    print("Energy scale (std of E):", round(qaoa.scale, 6))

    gamma, beta = [0.8], [0.4]
    print("\nQAOA circuit executed successfully.")
    print("Expected Ising energy at gamma=0.8, beta=0.4:",
          round(qaoa.expected_energy(gamma, beta), 6))