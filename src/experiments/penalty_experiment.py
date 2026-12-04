r"""
Stage 1 extension: how does the penalty strength change what QAOA does?

Run from the project root (takes a few minutes):
    python src\experiments\penalty_experiment.py

For each penalty value and each random seed this script
  1. builds the QUBO and Ising model with that penalty,
  2. optimises QAOA for p = 1 ... DEPTH (reusing qaoa_optimizer.py),
  3. records the exact probability of a valid portfolio and of the optimum.

It also records two properties of the energy landscape itself:
  wrong_gap  how far (as % of the energy spread) the best WRONG-count
             bitstring lies above the optimum  -> bigger = fewer invalid hits
  valid_gap  how far the 2nd-best VALID portfolio lies above the best
             -> bigger = easier for QAOA to tell the best from the rest

Results: results/stage1/penalty_experiment_raw.csv, _summary.csv, and a
figure if matplotlib is installed.
"""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data.raw.synthetic_data import (
    expected_returns, covariance_matrix, K, risk_aversion
)
from src.portfolio.qubo import construct_qubo, qubo_energy, calibrate_penalty
from src.quantum.qubo_to_ising import qubo_to_ising
from src.quantum.qaoa_circuit import QAOA
import src.quantum.qaoa_optimizer as optimizer

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
DEPTH = 3
SEEDS = [0, 1, 2, 3, 4]
PENALTIES = [None, 0.05, 0.2, 1.0]      # None = calibrated minimum (+5%)

# Shorter optimisation than the main run, because we repeat it many times.
# (The optimiser functions read these module-level settings.)
optimizer.N_RANDOM_STARTS = 2
optimizer.MAX_ITERATIONS = 300

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

n = len(expected_returns)
bitstrings = [np.array(b) for b in product([0, 1], repeat=n)]
is_valid = np.array([x.sum() == K for x in bitstrings])

p_min = calibrate_penalty(expected_returns, covariance_matrix, K,
                          risk_aversion, margin=1.0)

rows = []

for requested in PENALTIES:

    Q, constant, penalty = construct_qubo(
        expected_returns, covariance_matrix, K, risk_aversion,
        penalty_A=requested
    )
    energies = np.array([qubo_energy(Q, constant, x) for x in bitstrings])
    spread = energies.max() - energies.min()
    optimum_index = int(energies.argmin())

    wrong_gap = (energies[~is_valid].min() - energies.min()) / spread
    valid_sorted = np.sort(energies[is_valid])
    valid_gap = (valid_sorted[1] - valid_sorted[0]) / spread

    ising = qubo_to_ising(Q, constant)

    for seed in SEEDS:

        optimizer.rng = np.random.default_rng(seed)
        qaoa = QAOA(ising)

        gamma, beta, _ = optimizer.optimize_depth_one(qaoa)
        previous = (gamma, beta)

        for p in range(2, DEPTH + 1):
            gamma, beta, _ = optimizer.optimize_depth(qaoa, p, previous)
            previous = (gamma, beta)

        probabilities = qaoa.probabilities(gamma, beta)

        rows.append({
            "penalty": penalty,
            "penalty_over_minimum": penalty / p_min,
            "seed": seed,
            "depth_p": DEPTH,
            "p_valid": float(probabilities[is_valid].sum()),
            "p_optimum": float(probabilities[optimum_index]),
            "wrong_gap": wrong_gap,
            "valid_gap": valid_gap,
        })

        print(f"penalty {penalty:8.4f}  seed {seed}:  "
              f"P(valid) {rows[-1]['p_valid']:6.1%}   "
              f"P(optimum) {rows[-1]['p_optimum']:6.1%}")

raw = pd.DataFrame(rows)
raw.to_csv(OUTPUT_DIR / "penalty_experiment_raw.csv", index=False)

summary = raw.groupby("penalty").agg(
    penalty_over_minimum=("penalty_over_minimum", "first"),
    p_valid_mean=("p_valid", "mean"),
    p_valid_min=("p_valid", "min"),
    p_valid_max=("p_valid", "max"),
    p_optimum_mean=("p_optimum", "mean"),
    p_optimum_min=("p_optimum", "min"),
    p_optimum_max=("p_optimum", "max"),
    wrong_gap=("wrong_gap", "first"),
    valid_gap=("valid_gap", "first"),
).reset_index()
summary.to_csv(OUTPUT_DIR / "penalty_experiment_summary.csv", index=False)

print("\n" + "=" * 78)
print(f"PENALTY EXPERIMENT SUMMARY (p = {DEPTH}, {len(SEEDS)} seeds; "
      f"minimum sufficient penalty = {p_min:.4f})")
print("=" * 78)
print(f"{'penalty':>9s} {'x min':>6s}  {'P(valid)':>20s}  "
      f"{'P(optimum)':>20s}  {'wrong gap':>9s} {'valid gap':>9s}")
for _, r in summary.iterrows():
    print(f"{r.penalty:9.4f} {r.penalty_over_minimum:6.1f}  "
          f"{r.p_valid_mean:7.1%} ({r.p_valid_min:5.1%}-{r.p_valid_max:5.1%})  "
          f"{r.p_optimum_mean:7.1%} ({r.p_optimum_min:5.1%}-{r.p_optimum_max:5.1%})  "
          f"{r.wrong_gap:9.2%} {r.valid_gap:9.2%}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for column, label in [("p_valid", "P(valid portfolio)"),
                          ("p_optimum", "P(optimum)")]:
        grouped = raw.groupby("penalty")[column]
        x = grouped.mean().index.to_numpy()
        ax.errorbar(
            x, grouped.mean(),
            yerr=[grouped.mean() - grouped.min(), grouped.max() - grouped.mean()],
            marker="o", capsize=3, label=label,
        )
    ax.axhline(1 / 2 ** n, color="gray", ls="--", lw=1,
               label="random guessing, optimum")
    ax.set_xscale("log")
    ax.set_xlabel("penalty")
    ax.set_ylabel("probability")
    ax.set_title(f"Penalty vs QAOA success (p = {DEPTH}, {len(SEEDS)} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "penalty_experiment.png", dpi=160)
    print("\nFigure saved to:", OUTPUT_DIR / "penalty_experiment.png")
except ImportError:
    print("\n(matplotlib not installed: figure skipped)")

print("Raw results saved to:", OUTPUT_DIR / "penalty_experiment_raw.csv")