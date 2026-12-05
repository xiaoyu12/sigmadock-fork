# Flow-matching port: working notes

Porting the SE(3)^m generative process from score-based diffusion to Riemannian
flow matching, keeping the fragment decomposition, EquiformerV2 backbone and
force/torque mechanics head unchanged.

Precedent: `diff/` is adapted from Yim et al. `se3_diffusion` (FrameDiff) — see the
module docstrings in `so3_diffuser.py:9`, `se3_diffuser.py:8`, `r3_diffuser.py:3`.
The same authors' FrameFlow is the SE(3) flow-matching version of that machinery,
so the migration path for the borrowed component is already walked.

## 1. Code inventory (verified against the tree at d72697e)

| Current | Lines | Replacement |
|---|---:|---|
| `diff/so3_diffuser.py` — IGSO(3) expansion to L=1000, 1000x2000 pdf/cdf/score-norm grid cached to disk, inverse-CDF sampling | 405 | `R_t = exp_{R_0}(t log_{R_0}(R_1))`, target `log_{R_t}(R_1)/(1-t)` — needs only `so3_utils.log/exp` |
| `diff/r3_diffuser.py` — VP-SDE, `min_beta`/`max_beta`, `integrated_beta_t`, `calc_trans_0` | 138 | `x_t = (1-t)x_0 + t x_1`, target `u_t = x_1 - x_0` |
| `diff/se3_diffuser.py` — product wrapper | 213 | thin `diff/se3_flow.py` |
| **total** | **756** | ~150 |

Keep `diff/so3_utils.py` (242 lines) — log/exp maps are needed either way.

### Denoiser changes (`diff/denoiser.py`, 1304 lines)

| Symbol | Line | Action |
|---|---:|---|
| `_sample_diffusion` | 642 | -> `_interpolate` |
| `linear_mechanics` | 825 | unchanged |
| `newton_maruyama` | 862 | unchanged |
| `_compute_fragment_dynamics` | 919 | unchanged |
| `_get_scalings` | 976 | delete |
| `_compute_scores` | 1021 | -> identity on mechanics output |
| `_compute_true_scores` | 1091 | -> `_target_velocity` |
| `compute_losses` | 1215 | plain MSE + tangent-space MSE |

The mechanics head is the reason this is clean: `newton_maruyama` already produces
`F/m` and `I^-1 tau`, which `_compute_scores` then multiplies by
`r3_scaling`/`so3_scaling` to coerce into score space. Under flow matching those
are used directly as translational / angular velocity. Mass and inertia weighting
stay as an equivariant physical prior.

Config fields to drop live in **`oracle.py` (HPARAMS)** and denoiser defaults, not
only `config.py`; `config.py` holds `rot_score_method:112` and
`rot_score_scaling:113`.

## 2. Footguns found while verifying (fix or inherit deliberately)

- `config.py:113` — `rot_score_scaling` defaults to `"true"`, the numerically
  delicate branch (`d_log_f_d_omega`, the `omega < 1e-6` random-noise injection at
  `denoiser.py:1056-1066`, `safe_omega_scalar`). Only `conf/training/slurm.yaml`
  overrides it to `rms`. Anyone not using that config gets the fragile path.
- `diff/sampling.py` — `solver: Literal["euler","heun"]` is an exposed option but
  Heun is **not implemented** (`# TODO Heun's method` at :247 and :476). Setting
  `solver=heun` silently runs Euler today.
- `so3_diffuser.py:272` `sample_ref` carries `# NOTE: replace with sample uniform?`
  — the base distribution is IGSO(3) at t=1, not exactly uniform.

## 3. Baseline to beat (measured on this machine, 2x RTX A6000)

Released checkpoint `sample_checkpoint_0.ckpt`, 40 seeds, paper heuristic
(`-b * p^4`, p = mean of bond_lengths, bond_angles, tetrahedral_chirality,
internal_steric_clash, minimum_distance_to_protein):

| Set | Metric | Paper | Reproduced |
|---|---|---|---|
| PoseBusters v2 (307/308) | RMSD<2 | 80.5% | 81.8% |
| | RMSD<2 & PB-valid | 79.9% | 79.2% |
| Astex (85) | RMSD<2 | 90.6% | 89.4% |
| | RMSD<2 & PB-valid | 90.6% | 87.1% |

Use the **308-ID v2 subset** (not the 428-complex Zenodo archive, which the
PoseBusters authors superseded over crystal contacts). Sampler defaults are
already a deterministic ODE: `noise_scale: 0.0`, EDM/Karras spacing, rho=3,
25 Euler steps — so this port is *not* a stochastic->deterministic change.

### Where the headroom actually is (PB v2, N=40)

| Quantity | Value |
|---|---|
| Top-1 (RMSD<2 & valid) | 79.2% |
| Oracle combined (best of 40) | 87.6% -> **ranking gap 8.5 pts** |
| Oracle RMSD<2 | 92.8% -> **7.2% never solved in 40** |
| Top-1 accurate but PB-invalid | 2.6 pts |
| ...failing only intrinsic-geometry checks | **1.6 pts** |

Implication for framing: conditional path design should be justified by
**coverage / sample efficiency** (the 7.2%), not by chemical validity (1.6 pts).
The single largest gap is pose *ranking*, which no change to the generative
process addresses — the current ranker has zero learned parameters.

## 4. Ablation protocol

Change one thing at a time; FM objective and base distribution are confounded.

1. FM objective, base distribution unchanged (uniform-ish SO(3) + N(0,I)x2.7 A).
2. + informative base (RDKit conformer at pocket CoM, random global orientation).
3. + conditional path design (molecule stays assembled along the path).
4. + minibatch-OT coupling on the joint SE(3)^F state.

Report **accuracy vs NFE** and **oracle@N at matched compute**, and stratify by
rotatable-bond count — path designs built on "global SE(3) + small residual" bias
toward "the RDKit conformer is roughly right", which is exactly the assumption
that fails for flexible ligands.

## 5. Blockers

- **Training data.** PDBBind(v2020) is gated behind registration and is **not** on
  this machine; only the PoseBusters/Astex evaluation sets are (`data/`, gitignored).
  This blocks any retraining.
- **Compute.** Paper trains on 4 GPUs for ~4 days; this box has 2, so budget ~8
  days per run, times the ablation matrix above.
- Evaluation is already built: 40-seed PoseBusters ~3.5 h, Astex ~45 min at
  6-way concurrency. Aggregation scripts in `~/.cache/sigmadock-analysis/`.
