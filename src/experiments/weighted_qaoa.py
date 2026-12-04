import sys
import json
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_stage2_inputs import load_stage2_inputs
from src.portfolio.binary_weight_qubo import (
    construct_weight_qubo, all_unit_allocations, objective_value_many,
    calibrate_weight_penalty,
)
from src.classical.exact_weight_solver import (
    solve_exact_weights, continuous_optimum, describe,
)
from src.quantum.qubo_to_ising import qubo_to_ising
from src.quantum.qaoa_circuit import QAOA
from src.quantum.fast_qaoa import FastQAOA
import src.quantum.qaoa_optimizer as optimizer

parser = argparse.ArgumentParser()
parser.add_argument("--bits", type=int, default=2, help="bits per stock")
parser.add_argument("--units", type=int, default=4, help="budget units M")
parser.add_argument("--max-depth", type=int, default=4)
parser.add_argument("--shots", type=int, default=1000)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--starts", type=int, default=2,
                    help="random optimiser starts per depth")
parser.add_argument("--iters", type=int, default=300,
                    help="max optimiser iterations per start")
parser.add_argument("--engine", choices=["auto", "pennylane", "fast"],
                    default="auto")
parser.add_argument("--penalty-factor", type=float, default=1.0,
                    help="multiply the calibrated minimum penalty by this")
args = parser.parse_args()

BITS, UNITS = args.bits, args.units
suffix = "" if args.penalty_factor == 1 else f"_pf{args.penalty_factor:g}"
OUTPUT_DIR = PROJECT_ROOT / "results" / f"weighted_b{BITS}_m{UNITS}{suffix}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

optimizer.N_RANDOM_STARTS = args.starts
optimizer.MAX_ITERATIONS = args.iters
optimizer.rng = np.random.default_rng(args.seed)
assets, mu, cov, lam = load_stage2_inputs()
n = len(assets)
n_qubits = n * BITS

penalty = calibrate_weight_penalty(mu, cov, BITS, UNITS, lam) * args.penalty_factor
Q, constant, penalty = construct_weight_qubo(mu, cov, BITS, UNITS, lam,
                                             penalty_A=penalty)
ising = qubo_to_ising(Q, constant)

bits_all, units_all = all_unit_allocations(n, BITS)
bits_f = bits_all.astype(float)
energies = np.einsum("si,ij,sj->s", bits_f, Q, bits_f) + constant
valid = units_all.sum(axis=1) == UNITS
objective = objective_value_many(units_all, mu, cov, lam, UNITS)

optimum_index = int(energies.argmin())
best_exact, _ = solve_exact_weights(mu, cov, UNITS, 2 ** BITS - 1, lam)
assert tuple(units_all[optimum_index]) == best_exact["units"]   # QUBO agrees

w_cont, f_cont = continuous_optimum(mu, cov, lam)
f_opt = best_exact["objective"]

print("=" * 66)
print(f"WEIGHTED QAOA: {BITS} bits/stock, {UNITS} units, {n_qubits} qubits")
print("=" * 66)
print("Assets:", assets, "| risk aversion:", lam)
print(f"Valid portfolios: {valid.sum()} of {len(valid)} bitstrings "
      f"({valid.mean():.2%})")
print(f"Penalty: {penalty:.5f} (calibrated minimum +5%, x {args.penalty_factor:g})")
print(f"Exact optimum on this grid: {describe(assets, best_exact['weights'])}")
print(f"  objective {f_opt:.5f}   (best possible with any weights: "
      f"{f_cont:.5f}, gap {f_opt - f_cont:+.5f})")

engine_name = args.engine
if engine_name == "auto":
    engine_name = "pennylane" if n_qubits <= 12 else "fast"

qaoa = QAOA(ising) if engine_name == "pennylane" else FastQAOA(ising, args.seed)
print(f"Engine: {engine_name}   energy scale: {qaoa.scale:.5f}")

rows, saved = [], {}
previous = None
e_mean, e_min = float(energies.mean()), float(energies.min())

for p in range(1, args.max_depth + 1):

    before = qaoa.n_evaluations
    if p == 1:
        gamma, beta, energy = optimizer.optimize_depth_one(qaoa)
    else:
        gamma, beta, energy = optimizer.optimize_depth(qaoa, p, previous)
    previous = (gamma, beta)
    used = qaoa.n_evaluations - before

    probs = qaoa.probabilities(gamma, beta)
    p_valid = float(probs[valid].sum())
    p_opt = float(probs[optimum_index])
    valid_gap = (float(probs[valid] @ objective[valid]) / p_valid - f_opt
                 if p_valid > 0 else float("nan"))

    rows.append({
        "depth_p": p,
        "expected_energy": energy,
        "gap_closed": (e_mean - energy) / (e_mean - e_min),
        "p_valid": p_valid,
        "p_valid_random": float(valid.mean()),
        "p_optimum": p_opt,
        "p_optimum_random": 1 / len(valid),
        "optimum_enrichment": p_opt * len(valid),
        "mean_valid_objective_gap": valid_gap,
        "circuit_evaluations": used,
    })
    saved[p] = (gamma, beta, probs)

    with open(OUTPUT_DIR / f"params_p{p}.json", "w", encoding="utf-8") as f:
        json.dump({"depth": p, "gamma": gamma.tolist(), "beta": beta.tolist(),
                   "expected_energy": energy, "energy_scale": qaoa.scale}, f,
                  indent=4)

    print(f"p={p}: P(valid) {p_valid:6.1%} (random {valid.mean():.1%})   "
          f"P(optimum) {p_opt:7.3%} = x{p_opt * len(valid):.0f} random   "
          f"evaluations {used}")

pd.DataFrame(rows).to_csv(OUTPUT_DIR / "depth_results.csv", index=False)

P = args.max_depth
gamma, beta, probs = saved[P]
shots = args.shots

samples = qaoa.sample(gamma, beta, shots)
shifts = np.arange(n_qubits - 1, -1, -1)
sample_index = samples @ (2 ** shifts)

rng = np.random.default_rng(args.seed)
random_index = rng.integers(0, 2 ** n_qubits, size=shots)


def summarise(index):
    ok = valid[index]
    best = objective[index[ok]].min() if ok.any() else float("nan")
    return ok.mean(), (index == optimum_index).mean(), best


q_valid, q_hit, q_best = summarise(sample_index)
r_valid, r_hit, r_best = summarise(random_index)

print("\n" + "-" * 66)
print(f"FINITE-SHOT SAMPLING at p={P}, {shots} shots")
print("-" * 66)
print(f"{'':36s}{'QAOA':>13s}{'random':>13s}")
print(f"{'Valid portfolios':36s}{q_valid:13.1%}{r_valid:13.1%}")
print(f"{'Shots hitting the true optimum':36s}{q_hit:13.1%}{r_hit:13.1%}")
print(f"{'Best valid objective found':36s}{q_best:13.5f}{r_best:13.5f}")
print(f"{'  gap to the true optimum':36s}{q_best - f_opt:13.5f}{r_best - f_opt:13.5f}")
print(f"{'True optimum objective':36s}{f_opt:13.5f}")

counts = Counter(sample_index.tolist())
print("\nMOST FREQUENT MEASURED PORTFOLIOS")
rows_out = []
for index, count in counts.most_common():
    y = units_all[index]
    ok = bool(valid[index])
    rows_out.append({
        "bitstring": "".join(map(str, bits_all[index])),
        "count": count,
        "units": " ".join(map(str, y)),
        "weights": describe(assets, y / UNITS) if y.sum() else "(nothing)",
        "units_total": int(y.sum()),
        "valid": ok,
        "objective": float(objective[index]) if ok else np.nan,
        "is_optimum": index == optimum_index,
    })

for r in rows_out[:8]:
    tag = "OPTIMUM" if r["is_optimum"] else ("valid" if r["valid"]
                                              else f"{r['units_total']} units")
    print(f"  count {r['count']:4d}  {tag:8s} {r['weights']}")

pd.DataFrame(rows_out).to_csv(OUTPUT_DIR / f"sampling_p{P}.csv", index=False)
print("\nResults saved to:", OUTPUT_DIR)