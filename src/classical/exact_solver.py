import sys
from pathlib import Path
from itertools import combinations

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.portfolio.evaluation import evaluate_portfolio


def solve_exact(assets, expected_returns, covariance_matrix, K,
                risk_aversion):
    """
    Brute force: evaluate every way of choosing exactly K assets.
    For 6 assets and K = 3 that is only 20 portfolios, so we get the TRUE
    optimum. QAOA's answer will later be judged against this.

    Returns (best_portfolio, all_results sorted from best to worst).
    """
    all_results = []

    for combination in combinations(range(len(assets)), K):

        selection = [0] * len(assets)

        for index in combination:
            selection[index] = 1

        result = evaluate_portfolio(
            selection, assets, expected_returns,
            covariance_matrix, K, risk_aversion
        )

        all_results.append({
            "assets": result["selected_assets"],
            "selection": selection,
            "return": result["expected_return"],
            "variance": result["variance"],
            "risk": result["risk"],
            "objective": result["objective"],
        })

    all_results.sort(key=lambda r: r["objective"])

    return all_results[0], all_results


if __name__ == "__main__":

    from data.raw.synthetic_data import (
        assets, expected_returns, covariance_matrix, K, risk_aversion
    )

    best, results = solve_exact(
        assets, expected_returns, covariance_matrix, K, risk_aversion
    )

    print("Total portfolios evaluated:", len(results))

    print("\nOptimal portfolio:")
    print("Selected assets:", best["assets"])
    print("Expected return:", round(best["return"], 6))
    print("Variance:", round(best["variance"], 6))
    print("Risk:", round(best["risk"], 6))
    print("Objective value:", round(best["objective"], 6))

    print("\nAll portfolios, best to worst:")
    for rank, r in enumerate(results, start=1):
        print(
            f"{rank:2d}. {str(r['assets']):32s} "
            f"return={r['return']:.4f}  variance={r['variance']:.4f}  "
            f"objective={r['objective']:.5f}"
        )

    # Why return alone is not enough: compare with the 3 highest-return stocks
    top_return = sorted(
        range(len(assets)), key=lambda i: -expected_returns[i]
    )[:K]
    top_names = sorted(assets[i] for i in top_return)
    rank = [sorted(r["assets"]) for r in results].index(top_names) + 1

    print(f"\nThe {K} highest-return stocks are {top_names}.")
    print(f"As a portfolio they rank {rank} of {len(results)}.")