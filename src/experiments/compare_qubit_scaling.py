r"""
Stage 3: 
All sizes use the same six stocks, the same historical data and the same
risk aversion. Only the number of bits per stock changes
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_stage2_inputs import load_stage2_inputs
from src.classical.exact_weight_solver import solve_exact_weights, continuous_optimum

CONFIGS = [(1, 3), (2, 4), (3, 8)]          # (bits per stock, units)
OUTPUT_DIR = PROJECT_ROOT / "results" / "qubit_scaling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

assets, mu, cov, lam = load_stage2_inputs()
n = len(assets)
_, f_cont = continuous_optimum(mu, cov, lam)

available = []
for bits, units in CONFIGS:
    path = PROJECT_ROOT / "results" / f"weighted_b{bits}_m{units}" / "depth_results.csv"
    if path.exists():
        available.append((bits, units, pd.read_csv(path)))
    else:
        print(f"(skipping {bits} bits / {units} units: no results yet)")

if not available:
    raise SystemExit("Run weighted_qaoa.py first.")

common_depth = min(df.depth_p.max() for _, _, df in available)

rows = []
for bits, units, df in available:
    qubits = n * bits
    best, results = solve_exact_weights(mu, cov, units, 2 ** bits - 1, lam)
    at = df[df.depth_p == common_depth].iloc[0]

    rows.append({
        "bits_per_stock": bits,
        "units": units,
        "qubits": qubits,
        "weight_step": 1 / units,
        "bitstrings": 2 ** qubits,
        "valid_portfolios": len(results),
        "valid_fraction_random": len(results) / 2 ** qubits,
        "best_objective": best["objective"],
        "gap_to_continuous": best["objective"] - f_cont,
        "depth_p": common_depth,
        "qaoa_p_valid": at.p_valid,
        "qaoa_p_optimum": at.p_optimum,
        "random_p_optimum": 1 / 2 ** qubits,
        "optimum_enrichment": at.optimum_enrichment,
        "evaluations_up_to_depth": int(
            df[df.depth_p <= common_depth].circuit_evaluations.sum()),
        "zz_terms": qubits * (qubits - 1) // 2,
        "cnots_per_layer": qubits * (qubits - 1),
    })

summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT_DIR / f"summary_p{common_depth}.csv", index=False)

print(f"QUBIT SCALING (historical data, risk aversion {lam}, QAOA depth p = {common_depth})")
print("=" * 78)
print(f"{'qubits':>6s} {'step':>6s} {'valid/total':>14s} {'best obj':>9s} "
      f"{'gap to cont.':>12s} {'P(valid)':>9s} {'P(opt)':>8s} {'x random':>9s}")
for r in rows:
    print(f"{r['qubits']:6d} {r['weight_step']:6.1%} "
          f"{r['valid_portfolios']:>6d}/{r['bitstrings']:<7d} "
          f"{r['best_objective']:9.5f} {r['gap_to_continuous']:+12.5f} "
          f"{r['qaoa_p_valid']:9.1%} {r['qaoa_p_optimum']:8.3%} "
          f"{r['optimum_enrichment']:9.0f}")

print("\nCost side (per QAOA layer, all-to-all couplings):")
for r in rows:
    print(f"  {r['qubits']:2d} qubits: {r['zz_terms']:4d} ZZ terms, "
          f"{r['cnots_per_layer']:4d} CNOTs, "
          f"{r['evaluations_up_to_depth']} circuit evaluations to train")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = summary.qubits
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(q, summary.gap_to_continuous, "o-")
    axes[0].set_xlabel("qubits")
    axes[0].set_ylabel("objective gap to best possible weights")
    axes[0].set_title("Finer weights give a better portfolio")
    axes[0].set_xticks(q)
    axes[0].grid(alpha=0.3)

    axes[1].plot(q, summary.qaoa_p_optimum, "o-", label="QAOA")
    axes[1].plot(q, summary.random_p_optimum, "s--", label="random guessing")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("qubits")
    axes[1].set_ylabel("probability of the optimal portfolio")
    axes[1].set_title(f"...but the search gets harder (p = {common_depth})")
    axes[1].set_xticks(q)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "qubit_scaling.png", dpi=160)
    print("\nFigure saved to:", OUTPUT_DIR / "qubit_scaling.png")
except ImportError:
    print("\n(matplotlib not installed: figure skipped)")

print("Table saved to:", OUTPUT_DIR / f"summary_p{common_depth}.csv")