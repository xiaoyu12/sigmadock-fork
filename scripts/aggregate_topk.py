"""Top-k aggregation over N seeds, using the paper's F.2 ranking heuristic.

s_i = -b_i * p_i^4   (b = Vinardo affinity, p = mean of five PB checks)
Appendix F.2: "bond lengths, bond angles, tetrahedral chirality mismatch,
internal steric clash, and minimum distance to the protein", beta = 4.
In this codebase that is scoring="heuristic" with score_bias=0, pb_exponent=4.
"""
import sys
from pathlib import Path

import torch

from sigmadock.chem.statistics import (
    collect_posebusters,
    collect_scores,
    compute_top_k_statistics,
    sort_statistics_for_top_k,
)

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_pb40/results/posebusters/periodic")
PB_CHECKS = [
    "bond_lengths",
    "bond_angles",
    "tetrahedral_chirality",
    "internal_steric_clash",
    "minimum_distance_to_protein",
]

seed_dirs = sorted(
    [d for d in ROOT.glob("seed_*") if (d / "posebusters.pt").exists() and (d / "rescoring.pt").exists()],
    key=lambda p: int(p.name.split("_")[1]),
)
print(f"seed dirs with complete outputs: {len(seed_dirs)}")
if not seed_dirs:
    sys.exit("nothing to aggregate")

# Keys present in EVERY seed -- a key missing from one seed would misalign the
# per-sample lists that ranking indexes into.
key_sets = []
for d in seed_dirs:
    key_sets.append(set(torch.load(d / "posebusters.pt", weights_only=False)["rmsds"].keys()))
common = set.intersection(*key_sets)
dropped = max(len(s) for s in key_sets) - len(common)
dataset_keys = sorted(common)
print(f"complexes common to all seeds: {len(dataset_keys)}" + (f"  ({dropped} dropped)" if dropped else ""))

rmsds, pb_checks, pb_dicts = collect_posebusters(seed_dirs, dataset_keys)[:3]
scores = collect_scores(seed_dirs, dataset_keys, scoring="vinardo")[0]

print(f"\n{'N seeds':>8} | {'RMSD<2':>8} | {'& PB-valid':>11}   (Top-1, heuristic ranking)")
print("-" * 46)
rows = []
for N in [1, 5, 10, 20, 40]:
    if N > len(seed_dirs):
        continue
    s_rmsds, s_pb, _, _, s_used = sort_statistics_for_top_k(
        rmsds, pb_checks, pb_dicts, scores, dataset_keys,
        scoring="heuristic", score_name="Affinity", pb_checks=PB_CHECKS,
        score_bias=0.0, pb_exponent=4, seed=0,
    )
    ap, ap_pb, _ = compute_top_k_statistics(
        s_rmsds, s_pb, dataset_keys, N=N, ks=[1], rmsd_thresholds=[2.0],
        seed=0, total_used_scores=s_used,
    )
    a, b = 100 * ap[1][2.0], 100 * ap_pb[1][2.0]
    rows.append((N, a, b))
    print(f"{N:>8} | {a:7.1f}% | {b:10.1f}%")

print("\npaper (Table 1):  Nseeds=10 -> 74.7 / 72.2    Nseeds=40 -> 80.5 / 79.9")
