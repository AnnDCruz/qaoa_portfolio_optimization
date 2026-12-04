import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.quantum.qaoa_circuit import QAOA, build_synthetic_problem


MAX_DEPTH = 5            # optimise p = 1, 2, ..., MAX_DEPTH
N_RANDOM_STARTS = 4      # random starts per depth (besides the warm start)
MAX_ITERATIONS = 500
SEED = 123

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)


def optimize_depth_one(qaoa):
    gammas = np.linspace(0.05, 3.0, 30)
    betas = np.linspace(0.05, np.pi / 2, 16)

    grid = np.array([
        [qaoa.expected_energy([g], [b]) for b in betas] for g in gammas
    ])

    best_cells = np.argsort(grid, axis=None)[:3]
    candidates = [
        (gammas[k // len(betas)], betas[k % len(betas)]) for k in best_cells
    ]

    best = None
    for g0, b0 in candidates:
        result = minimize(
            lambda x: qaoa.expected_energy([x[0]], [x[1]]),
            [g0, b0],
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": MAX_ITERATIONS},
        )
        if best is None or result.fun < best.fun:
            best = result

    return best.x[:1], best.x[1:], float(best.fun)



def stretch(values, new_length):
    """Stretch a depth-(p-1) schedule to depth p by interpolation."""
    old = np.linspace(0, 1, len(values))
    new = np.linspace(0, 1, new_length)
    return np.interp(new, old, values)


def optimize_depth(qaoa, p, previous):
    
    padded = np.concatenate([
        np.append(previous[0], 0.0), np.append(previous[1], 0.0)
    ])
    padded_energy = qaoa.expected_energy(padded[:p], padded[p:])

    starts = [
        padded,
        np.concatenate([stretch(previous[0], p), stretch(previous[1], p)]),
    ]

    for _ in range(N_RANDOM_STARTS):
        starts.append(np.concatenate([
            rng.uniform(0.05, 2.0, p), rng.uniform(0.05, 1.5, p)
        ]))

    best = None
    for x0 in starts:
        result = minimize(
            lambda x: qaoa.expected_energy(x[:p], x[p:]),
            x0,
            method="COBYLA",
            options={"maxiter": MAX_ITERATIONS, "rhobeg": 0.2, "tol": 1e-9},
        )
        if best is None or result.fun < best.fun:
            best = result

    # Safety net: never return something worse than the padded start.
    if best.fun > padded_energy:
        return padded[:p], padded[p:], float(padded_energy)

    return best.x[:p], best.x[p:], float(best.fun)


# ---------------------------------------------------------
# 4. Run
# ---------------------------------------------------------

if __name__ == "__main__":

    problem = build_synthetic_problem()
    qaoa = QAOA(problem["ising"])

    n_states = 2 ** qaoa.n
    exact_energies = None

    print("=" * 60)
    print("STAGE 1 QAOA OPTIMIZATION (synthetic data, 6 qubits)")
    print("=" * 60)
    print("Assets:", problem["assets"])
    print("Qubits:", qaoa.n)
    print("Energy scale used to normalise gamma:", round(qaoa.scale, 6))
    print("Simulator: PennyLane default.qubit (exact)")

    rows = []
    previous = None

    for p in range(1, MAX_DEPTH + 1):

        evaluations_before = qaoa.n_evaluations

        if p == 1:
            gamma, beta, energy = optimize_depth_one(qaoa)
        else:
            gamma, beta, energy = optimize_depth(qaoa, p, previous)

        previous = (gamma, beta)
        used = qaoa.n_evaluations - evaluations_before

        print(f"\np = {p}")
        print("  gamma:", np.round(gamma, 4))
        print("  beta: ", np.round(beta, 4))
        print("  expected energy:", round(energy, 6))
        print("  circuit evaluations used:", used)

        rows.append({
            "depth_p": p,
            "expected_energy": energy,
            "gamma": gamma.tolist(),
            "beta": beta.tolist(),
            "circuit_evaluations": used,
        })

        with open(OUTPUT_DIR / f"qaoa_parameters_p{p}.json", "w",
                  encoding="utf-8") as file:
            json.dump({
                "qaoa_depth": p,
                "gamma": gamma.tolist(),
                "beta": beta.tolist(),
                "expected_energy": energy,
                "energy_scale": qaoa.scale,
                "circuit_evaluations": used,
            }, file, indent=4)

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "qaoa_depth_comparison.csv",
                              index=False)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("A random bitstring has mean energy (the offset):",
          round(problem["ising"].offset, 6))
    for row in rows:
        print(f"p={row['depth_p']}: expected energy "
              f"{row['expected_energy']:.6f}")
    print("\nParameters saved to:", OUTPUT_DIR)