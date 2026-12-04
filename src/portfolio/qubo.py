import sys
from itertools import product
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def calibrate_penalty(expected_returns, covariance_matrix, K,
                      risk_aversion, margin=1.05):

    mu = np.asarray(expected_returns, dtype=float)
    cov = np.asarray(covariance_matrix, dtype=float)
    n = len(mu)
    scale = risk_aversion / K ** 2

    def objective_part(x):
        return scale * x @ cov @ x - (mu / K) @ x

    states = [np.array(bits, dtype=float) for bits in product([0, 1], repeat=n)]
    valid = [objective_part(x) for x in states if x.sum() == K]
    f_best = min(valid)

    ratios = [
        (f_best - objective_part(x)) / (x.sum() - K) ** 2
        for x in states if x.sum() != K
    ]

    return float(max(max(ratios), 0.0) * margin + 1e-9)


def construct_qubo(expected_returns, covariance_matrix, K, risk_aversion,
                   penalty_A=None):
   
    mu = np.asarray(expected_returns, dtype=float)
    cov = np.asarray(covariance_matrix, dtype=float)
    n = len(mu)

    if penalty_A is None:
        penalty_A = calibrate_penalty(mu, cov, K, risk_aversion)

    Q = (risk_aversion / (K ** 2) * cov).copy()

    # Add expected return contribution to diagonal
    for i in range(n):
        Q[i, i] -= mu[i] / K

    # Add cardinality penalty
    for i in range(n):
        Q[i, i] -= penalty_A * (2 * K - 1)

        for j in range(i + 1, n):
            Q[i, j] += penalty_A
            Q[j, i] += penalty_A

    constant = penalty_A * (K ** 2)

    return Q, constant, penalty_A


def qubo_energy(Q, constant, bitstring):
    x = np.asarray(bitstring, dtype=float)
    return float(x @ Q @ x + constant)


if __name__ == "__main__":

    from data.raw.synthetic_data import (
        expected_returns, covariance_matrix, K, risk_aversion
    )

    Q, constant, penalty = construct_qubo(
        expected_returns, covariance_matrix, K, risk_aversion
    )

    print("Penalty (calibrated):", round(penalty, 5))
    print("\nQUBO Matrix:")
    print(np.round(Q, 4))

    print("\nConstant term:", round(constant, 5))