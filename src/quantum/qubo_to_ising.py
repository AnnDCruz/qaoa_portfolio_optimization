from dataclasses import dataclass

import sys
from pathlib import Path

import numpy as np

# Add project root to import path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


@dataclass
class IsingModel:
    """
    Ising form of a QUBO:
        E(z) = sum_i h[i] * z_i  +  sum_{i<j} J[(i, j)] * z_i * z_j  +  offset
    where each z_i is +1 or -1 (the eigenvalue of the Pauli-Z operator).
    """
    h: np.ndarray        # single-qubit terms, one per qubit
    J: dict              # pair terms, keys (i, j) with i < j
    offset: float        # constant that does not depend on z
    n_qubits: int


def qubo_to_ising(Q, constant=0.0):
    """
    Convert   E(x) = x^T Q x + constant    (x_i in {0, 1}, Q symmetric)
    into Ising form using   x_i = (1 - z_i) / 2.

    Where the formulas come from
    ----------------------------
    Diagonal term:   Q_ii x_i  = Q_ii (1 - z_i) / 2
                               = Q_ii/2  -  (Q_ii/2) z_i

    Pair term:  Q is symmetric, so x_i x_j appears twice in x^T Q x:
                2 Q_ij x_i x_j = 2 Q_ij (1 - z_i)(1 - z_j) / 4
                               = Q_ij/2 - (Q_ij/2) z_i - (Q_ij/2) z_j
                                 + (Q_ij/2) z_i z_j

    Collecting terms:
        h_i      = -Q_ii/2 - (1/2) * sum_{j != i} Q_ij
        J_ij     =  Q_ij / 2                          (i < j)
        offset   =  constant + sum_i Q_ii/2 + sum_{i<j} Q_ij/2
    """
    Q = np.asarray(Q, dtype=float)

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")

    if not np.allclose(Q, Q.T):
        raise ValueError("Q must be symmetric.")

    n = Q.shape[0]
    h = np.zeros(n)
    J = {}
    offset = float(constant)

    for i in range(n):
        # diagonal term
        h[i] -= Q[i, i] / 2
        offset += Q[i, i] / 2

        # pair terms (count each pair once)
        for j in range(i + 1, n):
            h[i] -= Q[i, j] / 2
            h[j] -= Q[i, j] / 2
            J[(i, j)] = Q[i, j] / 2
            offset += Q[i, j] / 2

    return IsingModel(h=h, J=J, offset=offset, n_qubits=n)


def bits_to_spins(bitstring):
    """x = 0 -> z = +1,   x = 1 -> z = -1   (z = 1 - 2x)."""
    return 1 - 2 * np.asarray(bitstring, dtype=int)


def ising_energy(model, spins):
    """Energy of one spin configuration z (entries +1 or -1)."""
    z = np.asarray(spins, dtype=float)

    energy = float(model.h @ z) + model.offset

    for (i, j), coupling in model.J.items():
        energy += coupling * z[i] * z[j]

    return energy


if __name__ == "__main__":

    from data.raw.synthetic_data import (
        assets, expected_returns, covariance_matrix, K, risk_aversion
    )
    from src.portfolio.qubo import construct_qubo

    Q, constant, penalty = construct_qubo(
        expected_returns, covariance_matrix, K, risk_aversion
    )
    ising = qubo_to_ising(Q, constant)

    print("Qubits:", ising.n_qubits)
    print("h terms:", len(ising.h))
    print("J terms:", len(ising.J))
    print("Offset:", round(ising.offset, 6))
    print("\nh (single-qubit terms):")
    for name, value in zip(assets, ising.h):
        print(f"  {name:5s} {value: .5f}")