import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.portfolio.evaluation import objective_value


def allocation_matrix(n_assets, bits_per_asset):
    """A[i, v] = 2^k if bit v is binary digit k of stock i, else 0."""
    A = np.zeros((n_assets, n_assets * bits_per_asset))

    for i in range(n_assets):
        for k in range(bits_per_asset):
            A[i, i * bits_per_asset + k] = 2 ** k

    return A


def decode_units(bits, n_assets, bits_per_asset):
    """Bits (one bitstring, or an array of them) -> units per stock."""
    A = allocation_matrix(n_assets, bits_per_asset)
    return np.atleast_2d(bits) @ A.T


def all_unit_allocations(n_assets, bits_per_asset):
    n_bits = n_assets * bits_per_asset

    if n_bits > 20:
        raise ValueError("Exact enumeration is only practical up to 20 qubits.")

    index = np.arange(2 ** n_bits, dtype=np.int64)
    shifts = np.arange(n_bits - 1, -1, -1, dtype=np.int64)
    bits = ((index[:, None] >> shifts) & 1).astype(np.int8)

    return bits, decode_units(bits, n_assets, bits_per_asset)


def calibrate_weight_penalty(expected_returns, covariance_matrix,
                             bits_per_asset, total_units, risk_aversion,
                             margin=1.05):

    n = len(expected_returns)
    _, units = all_unit_allocations(n, bits_per_asset)

    f = objective_value_many(units, expected_returns, covariance_matrix,
                             risk_aversion, total_units)
    d = units.sum(axis=1) - total_units
    valid = d == 0

    f_best = f[valid].min()
    ratios = (f_best - f[~valid]) / d[~valid] ** 2

    return float(max(ratios.max(), 0.0) * margin + 1e-9)


def objective_value_many(units, expected_returns, covariance_matrix,
                         risk_aversion, total_units):
    """f(w) for many allocations at once, with w = y / M (no renormalising)."""
    w = np.asarray(units, dtype=float) / total_units
    variance = np.einsum("si,ij,sj->s", w, covariance_matrix, w)

    return risk_aversion * variance - w @ expected_returns


def construct_weight_qubo(expected_returns, covariance_matrix, bits_per_asset,
                          total_units, risk_aversion, penalty_A=None):
    """Returns (Q, constant, penalty) with E(z) = z^T Q z + constant."""
    mu = np.asarray(expected_returns, dtype=float)
    cov = np.asarray(covariance_matrix, dtype=float)
    n = len(mu)
    M = total_units

    if cov.shape != (n, n) or not np.allclose(cov, cov.T):
        raise ValueError("Covariance must be a symmetric (n x n) matrix.")

    if (2 ** bits_per_asset - 1) * n < M:
        raise ValueError("Not enough bits to hand out all M units.")

    if penalty_A is None:
        penalty_A = calibrate_weight_penalty(
            mu, cov, bits_per_asset, M, risk_aversion
        )

    A = allocation_matrix(n, bits_per_asset)
    n_bits = A.shape[1]

    Q = (risk_aversion / M ** 2) * (A.T @ cov @ A)
    Q[np.diag_indices(n_bits)] += -(mu / M) @ A

    c = A.sum(axis=0)
    Q = Q + penalty_A * np.outer(c, c)
    Q[np.diag_indices(n_bits)] += penalty_A * 2.0 * (-M) * c
    constant = penalty_A * M ** 2

    return Q, float(constant), float(penalty_A)


if __name__ == "__main__":

    from src.data.prepare_stage2_inputs import load_stage2_inputs

    assets, mu, cov, lam = load_stage2_inputs()
    bits_per_asset, total_units = 2, 4

    Q, constant, penalty = construct_weight_qubo(
        mu, cov, bits_per_asset, total_units, lam
    )

    print("Assets:", assets)
    print("Bits per stock:", bits_per_asset, "| budget units:", total_units)
    print("Qubits:", Q.shape[0])
    print("Penalty (calibrated):", round(penalty, 5))
    print("Constant:", round(constant, 5))
    print("\nWhich qubit belongs to which stock and is worth how many units:")
    for i, a in enumerate(assets):
        print(f"  {a:5s} qubits {i * bits_per_asset}-"
              f"{i * bits_per_asset + bits_per_asset - 1}  "
              f"worth {[2 ** k for k in range(bits_per_asset)]} units")