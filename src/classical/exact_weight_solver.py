import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.portfolio.evaluation import portfolio_metrics, objective_value


def enumerate_allocations(n_assets, total_units, max_units):
    """Yield every tuple (y_1 ... y_n), 0 <= y_i <= max_units, sum = total."""

    def extend(index, remaining):
        if index == n_assets - 1:
            if remaining <= max_units:
                yield (remaining,)
            return

        for units in range(min(max_units, remaining) + 1):
            for rest in extend(index + 1, remaining - units):
                yield (units,) + rest

    return extend(0, total_units)


def solve_exact_weights(expected_returns, covariance_matrix, total_units,
                        max_units, risk_aversion):
    """Returns (best, all_results sorted best to worst)."""
    n = len(expected_returns)
    results = []

    for units in enumerate_allocations(n, total_units, max_units):
        w = np.array(units) / total_units
        m = portfolio_metrics(w, expected_returns, covariance_matrix)
        results.append({
            "units": units,
            "weights": w,
            "return": m["expected_return"],
            "variance": m["variance"],
            "objective": risk_aversion * m["variance"] - m["expected_return"],
        })

    results.sort(key=lambda r: r["objective"])
    return results[0], results


def continuous_optimum(expected_returns, covariance_matrix, risk_aversion):
    """Best long-only portfolio with ANY real weights (no grid)."""
    n = len(expected_returns)

    result = minimize(
        lambda w: objective_value(w, expected_returns, covariance_matrix,
                                  risk_aversion),
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
    )

    return result.x, float(result.fun)


def describe(assets, weights):
    return ", ".join(f"{a} {w:.1%}" for a, w in zip(assets, weights) if w > 1e-9)


if __name__ == "__main__":

    from src.data.prepare_stage2_inputs import load_stage2_inputs

    assets, mu, cov, lam = load_stage2_inputs()
    n = len(assets)

    w_cont, f_cont = continuous_optimum(mu, cov, lam)

    print("Assets:", assets)
    print("Risk aversion:", lam)
    print(f"\nContinuous optimum (no grid): {describe(assets, w_cont)}")
    print(f"  objective {f_cont:.5f}")

    # (bits per stock, budget units)
    grids = [(2, 4), (3, 8), (4, 16)]

    print("\nEffect of the weight grid")
    print(f"{'bits':>4s} {'units':>5s} {'step':>6s} {'qubits':>6s} "
          f"{'valid portfolios':>17s} {'objective':>10s} {'gap to continuous':>18s}")

    for bits, units in grids:
        best, results = solve_exact_weights(
            mu, cov, units, 2 ** bits - 1, lam
        )
        print(f"{bits:4d} {units:5d} {1 / units:6.1%} {n * bits:6d} "
              f"{len(results):17d} {best['objective']:10.5f} "
              f"{best['objective'] - f_cont:+18.5f}")
        print(f"       optimum: {describe(assets, best['weights'])}")

    # Detailed look at the smallest grid (the one used in Stage 2)
    bits, units = 2, 4
    best, results = solve_exact_weights(mu, cov, units, 2 ** bits - 1, lam)

    print(f"\nTop 8 portfolios for {bits} bits per stock, {units} units "
          f"({n * bits} qubits):")
    for rank, r in enumerate(results[:8], start=1):
        print(f"{rank:2d}. {describe(assets, r['weights']):38s} "
              f"return {r['return']:.3f}  variance {r['variance']:.4f}  "
              f"objective {r['objective']:.5f}")