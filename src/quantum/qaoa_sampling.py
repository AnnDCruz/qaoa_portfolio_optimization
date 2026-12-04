import sys
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.quantum.qaoa_circuit import QAOA, build_synthetic_problem
from src.portfolio.qubo import qubo_energy
from src.portfolio.evaluation import equal_weights, objective_value
from src.classical.exact_solver import solve_exact

parser = argparse.ArgumentParser()
parser.add_argument("--p", type=int, default=3, help="QAOA depth to sample")
parser.add_argument("--shots", type=int, default=1000)
parser.add_argument("--seed", type=int, default=123)
args = parser.parse_args()

P, SHOTS, SEED = args.p, args.shots, args.seed

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage1"
parameter_path = OUTPUT_DIR / f"qaoa_parameters_p{P}.json"

if not parameter_path.exists():
    raise FileNotFoundError(
        f"Parameters not found: {parameter_path}\n"
        "Run qaoa_optimizer.py first."
    )

with open(parameter_path, "r", encoding="utf-8") as file:
    saved = json.load(file)

gamma = np.array(saved["gamma"], dtype=float)
beta = np.array(saved["beta"], dtype=float)

if len(gamma) != P or len(beta) != P:
    raise ValueError("Saved parameters do not match the requested depth.")


problem = build_synthetic_problem()
assets = problem["assets"]
mu = problem["expected_returns"]
cov = problem["covariance_matrix"]
K = problem["K"]
lam = problem["risk_aversion"]
Q, constant = problem["Q"], problem["constant"]

best_classical, all_classical = solve_exact(assets, mu, cov, K, lam)
optimum_bits = tuple(best_classical["selection"])

qaoa = QAOA(problem["ising"])
n = qaoa.n

samples = qaoa.sample(gamma, beta, SHOTS)
qaoa_counts = Counter(tuple(int(b) for b in row) for row in samples)

rng = np.random.default_rng(SEED)
random_samples = rng.integers(0, 2, size=(SHOTS, n))
random_counts = Counter(tuple(int(b) for b in row) for row in random_samples)


def summarise(counts):
    """Feasibility, optimum frequency and best feasible objective found."""
    feasible = sum(c for bits, c in counts.items() if sum(bits) == K)
    optimum = counts.get(optimum_bits, 0)

    objectives = [
        objective_value(equal_weights(bits), mu, cov, lam)
        for bits in counts if sum(bits) == K
    ]
    best = min(objectives) if objectives else float("nan")

    mean_energy = sum(
        c * qubo_energy(Q, constant, bits) for bits, c in counts.items()
    ) / sum(counts.values())

    return feasible, optimum, best, mean_energy



print("=" * 60)
print("STAGE 1 QAOA FINITE-SHOT SAMPLING")
print("=" * 60)
print("Assets:", assets)
print("Qubits:", n)
print("QAOA depth:", P)
print("Shots:", SHOTS)
print("Gamma:", np.round(gamma, 4))
print("Beta: ", np.round(beta, 4))
print("Classical optimum:", best_classical["assets"],
      "objective", round(best_classical["objective"], 6))

q_feasible, q_optimum, q_best, q_mean = summarise(qaoa_counts)
r_feasible, r_optimum, r_best, r_mean = summarise(random_counts)

print("\n" + "-" * 60)
print(f"{'':34s}{'QAOA':>12s}{'random':>12s}")
print("-" * 60)
print(f"{'Valid portfolios (exactly K stocks)':34s}"
      f"{q_feasible / SHOTS:12.1%}{r_feasible / SHOTS:12.1%}")
print(f"{'Shots that hit the true optimum':34s}"
      f"{q_optimum / SHOTS:12.1%}{r_optimum / SHOTS:12.1%}")
print(f"{'Mean QUBO energy of the samples':34s}{q_mean:12.5f}{r_mean:12.5f}")
print(f"{'Best valid objective found':34s}{q_best:12.5f}{r_best:12.5f}")
print(f"{'True optimum objective':34s}{best_classical['objective']:12.5f}")

exact_probs = qaoa.probabilities(gamma, beta)
index = int(sum(b << (n - 1 - i) for i, b in enumerate(optimum_bits)))
print(f"\nExact probability of the optimum (infinite shots): "
      f"{exact_probs[index]:.1%}")
print(f"Uniform random guessing would give: {1 / 2 ** n:.1%}")

print("\nMOST FREQUENT MEASURED BITSTRINGS")
print("-" * 60)

rows = []
for bits, count in qaoa_counts.most_common():
    names = [assets[i] for i in range(n) if bits[i]]
    valid = sum(bits) == K
    objective = (
        objective_value(equal_weights(bits), mu, cov, lam) if valid else np.nan
    )
    rows.append({
        "bitstring": "".join(map(str, bits)),
        "count": count,
        "probability": count / SHOTS,
        "selected_assets": ", ".join(names),
        "valid": valid,
        "objective": objective,
        "qubo_energy": qubo_energy(Q, constant, bits),
        "is_optimum": bits == optimum_bits,
    })

for row in rows[:10]:
    tag = "OPTIMUM" if row["is_optimum"] else ("valid" if row["valid"] else "invalid")
    print(f"{row['bitstring']}  count {row['count']:4d}  "
          f"{tag:8s} {row['selected_assets']}")

print("\nNUMBER OF STOCKS SELECTED IN EACH SHOT")
print("-" * 60)
size_counts = Counter(sum(bits) for bits in qaoa_counts.elements())
for size in sorted(size_counts):
    print(f"  {size} stocks: {size_counts[size]} shots "
          f"({size_counts[size] / SHOTS:.1%})")

output_path = OUTPUT_DIR / f"qaoa_sampling_results_p{P}.csv"
pd.DataFrame(rows).to_csv(output_path, index=False)
print("\nResults saved to:", output_path)