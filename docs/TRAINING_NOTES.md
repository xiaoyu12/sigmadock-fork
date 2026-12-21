# SigmaDock reproduction — findings and run state

Working notes from the attempt to retrain SigmaDock on a single RTX A6000 (47.4 GiB)
and compare against the released checkpoint. `logs/` is gitignored; move anything
worth keeping into the repo proper.

## RUN COMPLETE: 2026-12-19 17:02 (read this first)

```
=== finished cleanly after 0 restarts  2026-12-19T17:02:28-08:00 ===
```

| | |
|---|---|
| final | **step 383,500, epoch 799/800**, 15.1M params |
| checkpoints | `experiments/sigmadock/0-12-05_22-18-51/checkpoints/` -- `periodic.ckpt` (383,500) and `last.ckpt` (378,377); both verified loadable |
| final losses | train/total 1.698 · val/R_score 2.541 · val/T_score 0.157 |
| stability | **11 days, 0 restarts, 0 OOMs, 0 watchdog kills** (wrapper up 12-08 12:55 -> 12-19 17:02) |

**QUOTE 383,500 STEPS, NOT 336,691.** The run ended on `max_epochs: 800`, not on
`max_steps`. The fix that makes `--max_steps` actually stop the Trainer
(d2c2fa7) is authored 12-08 12:55:50; the live process was relaunched at
12:55:40, ten seconds earlier, so it loaded the previous `train.py` where
max_steps only shaped the LR schedule. It therefore ran ~47,000 steps past the
intended budget at the LR floor (1e-5). Harmless, but the delivered model is not
the one the step budget specified. A future run started from current `main` WILL
stop at max_steps.

**The O(F^2) fragment cap held.** 11 days and zero OOM traces (still 29, all from
before the fix), against the ~20-minute crash cycle that preceded it. That is the
sustained evidence the earlier sections said was needed.

**But the cap still has ZERO rejections**, now across ~2.6M post-fix sample
draws. So the ambiguity recorded earlier is NOT resolved: the 12-08 restart also
broke the deterministic replay that kept redrawing one pathological sample, and
that alone could explain the recovery. The honest reading is that >128-virtual-node
ligands are rarer than the OOM traces made them look -- consistent with the
original failure being one recycled sample amplified by `cache_cycles: 8`, rather
than a recurring population. Anyone revisiting `MAX_LIGAND_VIRTUAL_NODES` should
start from that, not from an assumption that the cap is doing daily work.

**W&B is offline-only.** Run `g0oxe48j` never synced (firewall; see
`scripts/wandb_autosync.sh`). Metrics live at
`experiments/sigmadock/0-12-05_22-18-51/wandb_logs/`.

**Evaluation: DONE, and the reproduction holds** -- see the next section.

## EVALUATION (2026-12-20): reproduces the paper within ~1 point at N=10

Checkpoint evaluated: `periodic.ckpt` (step 383,500, epoch 799), EMA weights.

**PoseBusters 308, Top-1, 40 seeds, the paper's own ranking heuristic:**

| N seeds | ours RMSD<2 | ours & PB-valid | paper (Table 1) | gap |
|---|---|---|---|---|
| 1  | 59.5 % | 47.7 % | -- | -- |
| 5  | 72.2 % | 67.6 % | -- | -- |
| **10** | **73.9 %** | **71.6 %** | 74.7 / 72.2 | **-0.8 / -0.6** |
| 20 | 73.9 % | 72.9 % | -- | -- |
| **40** | **77.5 %** | **76.1 %** | 80.5 / 79.9 | -3.0 / -3.8 |

At N=10 this is within a point of the published figures -- effectively exact. At
N=40 it is ~3 points low. From ONE training run that gap cannot be attributed:
candidates are the max_epochs-not-max_steps schedule (see above), ordinary
training-seed variance, and the 2 complexes dropped (306/308). Separating them
needs a second training run and is not worth ~3 points. Do not report the N=40
gap as a defect of the method.

**PDBbind core set (285), single seed, no ranking:** 77.9 % RMSD<2, 73.7 %
PB-valid, 62.8 % both, median RMSD **0.85 A**. Sanity check only: the core set is
this repo's **validation** set (`val_exps`), NOT a held-out test set, and the
paper never uses it (no mention of core-set/CASF in 45 pages). Do not quote it as
a headline. Its PB failures are dominated by `minimum_distance_to_protein`
(17.5 %) -- poses sit slightly too close to the protein; geometry checks are
minor (bond lengths 6.0 %, steric clash 3.9 %).

### The first run of this was INVALID -- check your SDF before trusting numbers

An earlier 40-seed pass produced 78.1 / 77.1 and was **thrown away**. It ran
before d2c6671, when the sampler overrode each benchmark's `sdf_regex` with the
default in `conf/sampling/base.yaml`. For PoseBusters that selected
`*_ligand.sdf` instead of the `*_ligands.sdf` the benchmark config specifies, and
**143 of 308 complexes (46 %) differ between those two files**. The output is the
tell: result keys ended in `_ligand` rather than `_ligands`.

**Cheap check, run it every time:** the keys in `posebusters.pt` must end in
`_ligands` for the PB benchmark (308/308). If they end in `_ligand`, the run used
the wrong input and the numbers are void. The core-set pass was unaffected --
those directories hold a single SDF that both regexes match.

### Reproducing it

```bash
export PATH=/home/xiaoyut1/opt/gnina/bin:$PATH     # see GNINA note below
.venv/bin/python scripts/sample.py \
  ckpt=experiments/sigmadock/0-12-05_22-18-51/checkpoints/periodic.ckpt \
  data_dir=data experiment=posebusters \
  data.blacklist=scripts/posebusters_308_dirs.txt \
  postprocessing.scoring=vinardo data.batch_size=32 seed=$S output_dir=eval_pb40
.venv/bin/python scripts/aggregate_topk.py        # Top-1 vs N table above
```

**`scripts/posebusters_308_ids.txt` DOES NOT WORK as `data.blacklist`.** It holds
lowercase bare PDB codes (`5sak`), but `prune_pairs_with_ids` compares
`pdb_path.parent.stem`, i.e. the directory name (`5SAK_ZRY`). Nothing matches and
the run **fails silently**: `Dataset size: 0`, then exit 0 with no results.
`scripts/posebusters_308_dirs.txt` (added here) is the same 308 complexes as
directory names, and matches 308/308.

**Ranking = the paper's Appendix F.2 heuristic**, not a guess: `s = -b * p^4`,
`b` the Vinardo affinity, `p` the mean of exactly five PB checks (bond lengths,
bond angles, tetrahedral chirality, internal steric clash, minimum distance to
protein). Here: `scoring="heuristic"`, `score_name="Affinity"`, `pb_exponent=4`,
`score_bias=0`. Without GNINA you can only rank on PB checks -- the paper's
ablation D (67.2 / 66.1).

`aggregate_topk.py` intersects keys across seeds rather than unioning: a complex
missing from one seed would misalign the per-sample lists that ranking indexes
into, silently pairing scores with the wrong poses. Costs 2 complexes of 308.

### GNINA install (needed for Vinardo scoring; not a clean drop-in)

Binary at `/home/xiaoyut1/opt/gnina/gnina` (v1.3.2, 1.43 GB, from the project's
GitHub releases). It needs CUDA/cuDNN this host has **only inside the venv**
(shipped by torch): it fails on `libcudnn.so.9`, then `libnvToolsExt.so.1`.
`/home/xiaoyut1/opt/gnina/bin/gnina` wraps it, setting `LD_LIBRARY_PATH` from the
venv's `nvidia/*/lib` before exec -- works from a clean environment, nothing
added to global shell config. Put that `bin/` on PATH.

### Throughput: the bottleneck is CPU, not GPU

40 seeds x 308 complexes. **GNINA rescoring is CPU-bound** (~434 % CPU) and the
GPU sits at **0 %** during it, so one worker per GPU wastes the machine (64
cores, load ~12). Measured on 2x A6000:

| workers | per seed | throughput | 40 seeds |
|---|---|---|---|
| 2 (1/GPU) | 1260 s | 0.095 seed/min | ~7 h |
| **6 (3/GPU)** | 1668 s | **0.214 seed/min** | **~3 h** |

Each worker holds ~9.2 GB of a 49 GB card, so 3/GPU fits with room. Seeds come
from a shared queue where `mkdir` is the atomic claim -- two workers on one seed
would write the same `seed_N/` concurrently and corrupt the `.pt` files.

**Never `pkill -f` a pattern your own launcher's command line contains.** A
launcher whose heredoc mentioned `scripts/sample.py` ran `pkill -f "[s]ample.py"`
and killed its own shell (exit 144, zero output, nothing logged). The `[s]` trick
only shields the `pkill` process, not a parent embedding the pattern. Kill by PID
with a `/proc/<pid>/exe` check instead.

## How to run / resume

Two GPUs (1.88x faster per step; see the 2-GPU DDP section for the caveat):

```bash
CUDA_VISIBLE_DEVICES=0,1 DEVICES=2 CONFIG=conf/training/local_2gpu_ddp.yaml \
  NUM_WORKERS=12 nohup bash scripts/train_resilient.sh > logs/train_2gpu.log 2>&1 &
```

One GPU:

```bash
CUDA_VISIBLE_DEVICES=1 CONFIG=conf/training/local_1gpu_safe.yaml NUM_WORKERS=24 \
  nohup bash scripts/train_resilient.sh > logs/train_safe.log 2>&1 &
```

Both configs give the same effective batch of 40, so a run can be resumed across
them without changing the optimization.

USE THE COMMAND ABOVE VERBATIM. Do not reconstruct it from a running process's
/proc/<pid>/environ -- on 2026-12-08 a restart did exactly that, missed DEVICES
and NUM_WORKERS, and came up SILENTLY single-GPU: `DEVICES="${DEVICES:-1}"` in
the wrapper defaults to 1, and nothing in the log flags it except
"Starting with 1 processes". That is not cosmetic: batch_size is GLOBAL and
divided by world_size, so 1 GPU runs 8/device instead of 4/device -- DOUBLE the
per-device memory, i.e. the exact OOM pressure the fragment cap exists to
relieve. After any restart, confirm:

    grep "Starting with" logs/train_2gpu.log | tail -1   # want "2 processes"
    nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l   # want 2

Watching a long run to completion (survives the session that starts it):

```bash
setsid nohup bash scripts/watch_to_max_steps.sh >/dev/null 2>&1 < /dev/null &
tail -f logs/watch_to_max_steps.log     # hourly step/ETA, ALERT lines, FINAL block
```

It exits on its own at a terminal outcome and writes one of:
`FINAL REACHED` (hit max_steps), `FINAL DONE` (wrapper logged "finished cleanly"),
`FINAL FAILED` (crash-loop guard gave up), `FINAL STOPPED` (wrapper vanished with
no clean-finish marker). On rc=0 the wrapper exits rather than relaunching, so a
run that reaches max_steps stops cleanly and does NOT crash-loop.

Self-healing: on crash it relaunches from the newest of `last.ckpt` / `periodic.ckpt`
under `experiments/sigmadock/<seed>-<timestamp>/checkpoints/`. Progress lives in those
checkpoints, NOT in this file. Restart history: `logs/restarts.log`.

On a HANG rather than a crash (the DDP single-rank-OOM deadlock), the watchdog kills
and restarts after `HANG_SECONDS` (default 1200), armed after `HANG_GRACE` (1200).
Lower them for a faster-cycling run; both are env vars.

To stop a run by hand, SIGTERM the `scripts/train.py` process (the wrapper then sees
rc 143 and exits without relaunching). Never `pkill -f` on a pattern that your own
command line contains -- it matches your shell and kills it.

## OOM: RESOLVED 2026-12-08 -- see "The real cause" below.

## OOM: the recorded root cause is REFUTED (2026-12-07)

The section below attributes the OOM to the protein-ligand graph exploding at
high sigma. Four measurements on the real pipeline say that cannot be it. The
section is kept for its batch-size sweep (still valid), but its MECHANISM is
wrong. Probes: $CLAUDE_JOB_DIR/tmp/{oom_probe,oom_tail,v2v_probe,edge_breakdown,dyn2}.py

**1. MAX_NUM_NEIGHBORS=32 is INERT -- it never binds.** Measured contacts per
protein atom (the quantity the cap bounds) across sigma 0-8 A on real
coordinates: depth_max 2.5-6.7, depth_mean 1.2-2.1. `edges_cap == edges_raw` at
every sigma, for every complex tried, including 148-atom ligands. The cKDTree is
built on LIGAND atoms and queried per PROTEIN atom, so the cap bounds DEPTH
(ligand neighbours per protein atom) and never BREADTH (how many protein atoms
have any contact). Breadth is what grows: 42 -> 153 while depth FALLS. The cap
is on the wrong side of the query. That is why tightening it did nothing -- and
why 32 -> 16 would also do nothing. Do not spend more time on it.

**2. Protein-ligand edges are far too small to be the spike.** Of 108 complexes
with >100-atom ligands, the worst produces 2,342 inter_complex edges, and ALL
108 are removed by MAX_TORSIONAL_BONDS=20 before they reach the model (0/108
survive). Real surviving complexes give ~200-500.

**3. Dynamic edges do NOT grow with sigma -- they SHRINK.** Rebuilding the
dynamic graph on fragment-wise rigid displacements, exactly as the denoiser
does (cutoffs 4.0/15.0/10.0 A / dimensional_scale):

    sigma(A)   0.0   0.7   1.4   2.7   5.4   10.8
    dynamic    240   239   233   230   204    184     <- decreasing
    max        500   504   446   638   422    520

The dominant dynamic family is inter_fragments, not inter_complex. As the
ligand scatters it leaves the pocket and makes FEWER contacts, which is the
opposite of the recorded claim.

**4. The whole graph cannot reach the logged size.** Real per-type breakdown
(40 complexes):

    protein_v2v  494 (45%)   protein_bonds 380 (34%)   ligand_bonds 66
    ligand_v2a    56         fragment_triangulation 45  ligand_v2v 33
    TOTAL/complex: p50 1,111  p90 1,540  max 1,798

p50 1,111 matches this file's own "typical ~1,280/complex", so the probe is
faithful. Worst case static+dynamic is ~1,738/complex -> **~7,000 for a batch of
4, against the logged 116,712 -- a 17x gap.**

`protein_v2v` is worth knowing about independently: an 18 A cutoff between
residue-level virtual nodes makes it a near-COMPLETE graph (measured density
0.78 of residues^2), so it is the largest family and scales quadratically with
pocket size. But pockets are bounded (median 489, max 1,333 atoms, 2.73x), so it
cannot deliver 17x either.

### What this leaves

The memory spike is NOT produced by graph construction. n=116,712 at
`so3.py:262` is a real tensor dim (`[n, 14, C]`, and 14 = lmax 3 / mmax 2
coefficients checks out), but no reachable graph has that many edges, so either
that figure was captured somewhere the first dim is not raw edges (edges x heads,
or a different call site), or it came from a path these probes do not exercise --
note StructuralConfig defaults `include_protein_ligand_interactions: False`
whereas training sets it True.

DECISIVE NEXT EXPERIMENT -- instrument the REAL run, not another synthetic probe:
log `(sigma, n_edges_by_type, n_nodes, torch.cuda.max_memory_allocated())` at the
top of the denoiser forward, and dump the last record on OOM. One crash then
names the quantity that blows up. Synthetic probes have now been pushed as far
as they go.

PRACTICAL LEVER, independent of the diagnosis: training runs in **full fp32**
(`RunConfig.precision = None` -> Lightning "32-true"; `cuda_precision: high` only
sets TF32 matmul, not activation dtype). The logged failure was a 1.558 GiB
allocation, and 116,712 x 14 x 256 x 4 bytes = 1.558 GiB exactly -- i.e. fp32.
`precision: bf16-mixed` keeps fp32 weights/grads and casts only forward
activations, roughly halving activation memory WITHOUT touching the graph the
model sees. Untried. Risk: bf16 has 8 mantissa bits and this is an SE(3)
equivariant net with Wigner-D rotations, so validate on a short run (loss curve
vs fp32 over a few hundred steps + peak memory) before trusting it. Unlike
tightening MAX_NUM_NEIGHBORS, it is not a fidelity-for-stability trade on the
graph -- but it IS a numerics change.

## The OOM — the PRE-INSTRUMENTATION claim (mechanism WRONG, see above and below)

`denoiser.py:756` rebuilds the protein-ligand interaction graph from the NOISED
positions on every forward pass, and sigma is drawn per batch. At high sigma the
ligand fragments scatter through the pocket and many protein atoms acquire ligand
neighbours at once.

Instrumenting the einsum at `so3.py:262` (tensor is `[n_edges, 14, 256]`):

| batch-of-10        | edges   | tensor    |
|--------------------|---------|-----------|
| typical            |  12,800 | 0.17 GiB  |
| busy               |  34,954 | 0.47 GiB  |
| the one that OOMed | 116,712 | 1.558 GiB |

That is ~11,700 edges/complex vs ~1,280 typical. The process already held 46.2 of
47.4 GiB when the 1.56 GiB request failed.

Upstream trained the same 10/device across 4 GPUs; 46 GiB fits an 80 GiB A100, which
is why this never surfaced for the authors. It is a card-size problem, not a defect.

### Batch size does NOT fix it

- batch 10: OOM at 46.2 GiB after ~12 min
- batch  5: OOM at 47.0 GiB after ~90 min (peak sat at 41.6 GiB for 13 min, then
  jumped to 48.1 GiB in a single 20s sample)

Smaller batches lower the PROBABILITY a high-sigma batch exceeds the ceiling, not the
ceiling. The auto-restart wrapper is what makes the run viable, not the batch size.
Cost: a crash ~every 90 min, ~14 min each (lost steps + startup) => ~15% overhead.

### Batch-size sweep (measured, not predicted)

| batch | plateau | within-epoch rate | crash interval | duty | effective    | ETA     |
|-------|---------|-------------------|----------------|------|--------------|---------|
| 10    | 46.2 GB | -                 | ~12 min        | ~46% | unusable     | -       |
| 5     | 40.5 GB | 4.29 s/step       | ~68 min (47,90)| 83%  | 5.17 s/step  | 19.9 d  |
| 4     | 38.4 GB | 4.83 s/step       | ~114 min       | 89%  | 5.42 s/step  | 20.9 d  |

(crash cost ~14 min each: <=100 steps lost + ~7 min startup)

**No batch size materially helps -- they all land at ~20-21 days.** batch 4 crashes
less often but is 12.6% slower per step, and the two effects cancel (batch 5 is in
fact ~5% better on raw throughput). The spike, not the plateau, decides failure.

WHY batch size fails, confirmed at 05:51 on 2026-12-06: a batch-4 run OOMed on a
**1.56 GiB** allocation -- the SAME n=116,712 edges as the original batch-10 failure.
At batch 10 that is ~11,700 edges/complex; at batch 4 it is ~29,000/complex. So the
spike comes from individual pathological (complex, sigma) pairs, NOT from batch
aggregate. Shrinking the batch removes bystanders, not the offender. A single bad
complex at high sigma can breach the ceiling on its own, which is why 10 -> 5 -> 4
barely moved the needle and why batch 3/2 would not either.

Corollary: the ONLY fix that addresses the mechanism is bounding edges per source
atom (`MAX_NUM_NEIGHBORS`), or more GPU memory.

Current setting is batch 4 x 10 accum (effective batch 40, gradients unchanged). Kept
for OPERATIONAL reasons -- half the interruptions on an unattended multi-week run --
not for speed.

CAUTION: an earlier version of this table declared batch 4 the winner on the strength
of "0 crashes in 1 hour". That was one incomplete interval; it crashed at 114 min and
the verdict flipped. Do not call a crash-interval winner on a single window.

Note the diminishing returns: dropping 5 -> 4 moved the plateau only 40.5 -> 38.4 GB,
not the ~7 GB predicted. The allocator's reserved high-water mark tracks the largest
spike seen, so shrinking the batch does not buy proportional headroom. Batch size
modulates crash FREQUENCY, never the ceiling -- do not expect batch 3 to fix it.

The only lever that attacks the mechanism is tightening `MAX_NUM_NEIGHBORS` (32 -> 16),
which bounds the spike directly but changes the graph the model sees (the release
trained with NO cap) -- a fidelity-for-stability trade, not a free win.

## The real cause: ligand_v2v is O(F^2) in fragments (2026-12-08, SOLVED)

The tracer from 6eab9a0 captured 29 OOM events (`logs/oom_trace.jsonl`). Every
one of them says the same thing. Worst-case record:

| edge family        | failing | normal      | factor |
|--------------------|---------|-------------|--------|
| **ligand_v2v**     |  73,766 | 102-200     | ~500x  |
| **ligand_v2a**     |  20,736 | 230-258     | ~85x   |
| complex_lv2pv      |  10,272 | 844-1,538   | ~8x    |
| inter_complex      |   1,566 | 938-1,432   | NORMAL |
| protein_v2v        |   1,018 | 1,376-2,704 | NORMAL |

Across all 29 events: ligand_v2v alone is 67% of all edges, ligand_v2v+ligand_v2a
is 86%, and inter_complex/protein_v2v are normal in EVERY failing batch. Largest
event 217,884 edges. `max_sigT` is pinned at ~1.000 throughout.

MECHANISM: ligand_v2v is near-complete over ligand VIRTUAL nodes (one per
fragment), so it grows as O(F^2) and nothing downstream bounds it. Measured on
700 random training complexes with the torsional filter ACTIVE (the distribution
training actually sees): p50=5, p95=10, p99=13, p99.9=54, **max=143**. The
failing batches carry **272-384**, which squares into 74k-148k edges where a
normal complex gives 25-170.

METHOD NOTE -- a first pass at this scan used `skip_bounds_check=True` to
disable the new cap and reported max=76 over 600 complexes. That number is
WRONG: the flag gates BOTH the new cap and MAX_TORSIONAL_BONDS, so the sample
included large peptides training never sees. Disable only the cap
(`sigmadock.data.MAX_LIGAND_VIRTUAL_NODES = -1`) and leave skip_bounds_check
False.

`MAX_TORSIONAL_BONDS` does not catch these: it bounds rotatable bonds on the
INPUT MOLECULE, not the fragment count the fragmenter actually emits.

FIX (3068057, cap revised): `MAX_LIGAND_VIRTUAL_NODES = 128` in oracle.py,
enforced in `SigmaDataset.__getitem__` beside the torsional check, so rejects
take the same `force_retry` path.

CALIBRATION: there is a clean gap between the legitimate tail (p99=13, one
outlier at 143) and the pathological cluster (272+). EVERY cap from 48 to 128
rejects exactly the same 1/700 = 0.14%, so the choice is a margin decision, not
a data one. 128 loses no more measured data than 48 while retaining any
unsampled 50-128-fragment ligand, and bounds ligand_v2v at ~16,384 edges --
below the 34,954-edge batch recorded as survivable above, and 4.5x below the
73,766 that OOMs. The first cap shipped was 48, chosen off a 150-complex sample
whose max was 13; the 700-complex scan showed that sample understated the tail.

### Correcting the 2026-12-07 elimination argument

The refutation above concluded "no reachable graph has that many edges, so
116,712 was probably not a raw edge count." **That inference was wrong.** It was
a raw edge count -- the traces show 109k-218k directly. The error was scope: the
probes measured the protein-ligand families and NORMAL ligands, and never asked
what a pathological ligand does to the ligand-internal graph. Every individual
measurement in that section still holds (MAX_NUM_NEIGHBORS really is inert); the
conclusion drawn from them over-reached. Instrumenting the real run was the step
that settled it, as that section predicted.

### Why it became a 7-hour outage, not a normal OOM cycle

Resume is deterministic and `cache_cycles: 8` recycles each sample, so one
pathological complex was redrawn every attempt and OOMed BEFORE the first
checkpoint at step 100. The watchdog's 240s OOM fast-path needs a checkpoint
newer than the attempt start, so it could not arm and fell back to the 1200s
grace: every attempt burned 1203s for zero progress, 03:35 -> 10:43. Fixed
separately -- the watchdog now also arms on an OOM newer than the attempt start,
and measures the deadline from the OOM itself.

### bf16-mixed: TRIED 2026-12-14, it DOES NOT RUN (see its own section below)

## bf16-mixed does NOT run on this codebase (measured 2026-12-14)

Earlier notes called `precision: bf16-mixed` an untried lever that would "roughly
halve activation memory WITHOUT touching the graph". **That framing was wrong
twice over**: it does not run at all without code changes, and the first thing it
breaks is the diffusion math, not the score network where the numerics risk was
predicted.

Method: both arms resumed from a COPY of the production checkpoint (step 230300,
epoch 479) in an isolated `experiments/bf16_probe/<arm>/`, 40 optimiser steps,
batch 4, 1 GPU, identical seed and code, differing only in `--precision`.
Peak memory sampled per-PID so the concurrent production run could not pollute
it. Production was untouched throughout (restarts/HUNG/traces unchanged).

| arm | result |
|---|---|
| `32-true` (control) | rc=0, `loss_train/total` 1.56821, **peak 7,250 MiB** |
| `bf16-mixed` | **fails to run** -- two distinct dtype blockers |

**Blocker 1 (fixed, then reverted) -- the SE(3)/IGSO(3) forward noising.**
`so3_diffuser.py:95 d_log_f_d_omega`, reached via `denoiser._sample_diffusion`
-> `se3_diffuser.forward_marginal` -> `so3_diffuser.score`:

    RuntimeError: expected scalar type Float but found BFloat16

It indexes precomputed fp32 IGSO(3) tables and does masked assignment, so it
breaks the moment autocast hands it bf16. Fixed by excluding that path from
autocast (these are small per-fragment tensors; fp32 there costs nothing, and the
activation memory bf16 targets lives in the score network, which stays autocast):

```python
# in SigmaDockDenoiser._sample_diffusion, replacing the plain call
if T0.is_cuda:
    with torch.autocast("cuda", enabled=False):
        sampled = self.diffuser.forward_marginal(T0.float(), R0.float(), t_batch.float())
else:
    sampled = self.diffuser.forward_marginal(T0, R0, t_batch)
```

Verified to clear blocker 1. REVERTED afterwards -- see "why we stopped".

**Blocker 2 (not fixed) -- the score network's autocast boundaries.**
`net/model.py:498 compute_node_embedding`, with the error REVERSED:

    RuntimeError: expected scalar type BFloat16 but found Float

`node_features_l0` is allocated `dtype=data.x.dtype` (bf16 under autocast), but
autocast deliberately keeps some ops (layer norm, softmax) in fp32, so certain
per-entity encoders return fp32 into a bf16 buffer. Scope of the remaining work:
2 preallocations and 7 masked assignments in `model.py`, plus whatever the
SO(3)/Wigner-D paths surface next. Each is a one-line cast, but blocker 1
revealed blocker 2 and the same is likely again -- this is a mixed-precision
PORT of the score network, not a config flag.

**Why we stopped, and why the code was reverted.** bf16 was proposed as OOM
mitigation when the run crashed every ~20 min. That motivation is gone: the
O(F^2) fragment cap fixed the OOM, the run has been stable for 6+ days, and the
fp32 control peaks at **7,250 MiB of 49,140 available**. There is no memory
pressure left to relieve, so porting numerically sensitive code in a paper
reproduction buys headroom nobody needs. The blocker-1 patch above is recorded
here rather than carried in the tree, where no code path would exercise it.

If anyone resumes this: apply the patch above, then fix blocker 2 by casting at
the assignment (`node_features_l0[node_mask] = node_features.to(node_features_l0.dtype)`)
and expect at least one more site downstream.

## Hypotheses that were tested and REFUTED

Recorded so nobody re-runs them:

- **Large pockets.** All 19,158 pockets: median 489, max 1,333 atoms (2.7x). Zero
  entries at >=3x median.
- **Giant peptide ligands.** All 194 ligands >=245 atoms are rejected by
  `MAX_TORSIONAL_BONDS=20` (they have 53-85) and silently swapped by `force_retry`.
  They never reach the model.
- **`force_retry` causing the DDP desync.** `__getitem__` always returns a sample, so
  both ranks see identical batch *counts*. (True, and the real desync was batch
  *size*, not count -- see bug 7.)
- **The EMA `on_train_epoch_end` logging causing the DDP desync.** Plausible and
  wrong; the cause was `WORLD_SIZE` resolution order. See bug 7.
- **Dataloader starvation.** Raising workers 10 -> 24 lifted GPU utilisation 21% ->
  47% but changed step rate not at all (4.26 -> 4.29 s/step, both measured strictly
  within an epoch). GPU "utilisation" only reports kernel residency; do not optimise
  against it.

## Bugs found and fixed

1. `conf/training/slurm.yaml` LRs (`1e-4`) parsed as STRINGS under YAML 1.1 and crash
   AdamW. The shipped config never ran. Fixed + numeric coercion in `scripts/train.py`.
2. `RunConfig.__post_init__` rescaled `batch_size` on every `dataclasses.replace()`,
   decaying it geometrically (32 -> 10 -> 5 -> 2). Fixed with `_scaled_batch_size`.
3. `--resume_from_checkpoint auto` looks in `args.exp_dir/"checkpoints"` but
   ModelCheckpoint writes to `experiments/<exp>/<seed>-<ts>/checkpoints/`, so it finds
   nothing and SILENTLY RESTARTS FROM STEP 0. Pass the path explicitly.
4. Checkpoints were only written at validation (~45 min) while crashes come every
   ~90 min at batch 5 / ~12 min at batch 10. Added opt-in `ckpt_every_n_steps`
   (default 0 = off, so no behaviour change for anyone else).
5. PyTorch 2.6 flipped `torch.load` to `weights_only=True`; these checkpoints store
   `pathlib.PosixPath` in hyper_parameters, so EVERY resume died with
   `UnpicklingError` and the wrapper crash-looped. Fixed via `weights_only=False`.
   NOTE: the wrapper logged "resuming from ..." and looked healthy -- only a live
   kill-and-restore test exposed it.
6. `--max_epochs 512` binds before `--max_steps`: this fork does 479 steps/epoch, so
   the run would have stopped at 245,248 steps -- 75% of the release -- looking
   complete. Now step-bound.
7. **The 2-GPU DDP hang: `WORLD_SIZE` resolved too early.** `batch_size` is a
   GLOBAL batch; `RunConfig.__post_init__` divides it by `os.environ["WORLD_SIZE"]`.
   Lightning sets `WORLD_SIZE` in `_SubprocessScriptLauncher.launch()`
   (`strategies/launchers/subprocess_script.py:126`) -- during `Trainer.fit()`, and
   only in the env of the children it spawns for local ranks 1..N-1 (line 128). The
   main process stays local rank 0 and parsed its config long before that, so
   **rank 0 kept the global batch while every other rank divided it.** Verified
   directly: same config, `WORLD_SIZE` unset -> `batch_size=8`; `WORLD_SIZE=2` ->
   `batch_size=4`.
   Different per-device batches => dataloaders of different lengths => rank 0
   (bigger batch, fewer steps) reaches epoch end while rank 1 is still doing
   training-step allreduces => exactly the observed rank0-ALLREDUCE /
   rank1-BROADCAST mismatch at the same SeqNum and the 30 min NCCL timeout.
   Fixed by `_resolve_world_size()` in `scripts/train.py`, which sets `WORLD_SIZE`
   from `--devices` (handling `auto`/`-1`/list/str) before the first `RunConfig` is
   built, and never overwrites a value Lightning already set.
   This also retro-explains the old note that "20/device OOMs because rank0 carries
   the EMA shadow model": with `local_2gpu.yaml`'s `batch_size: 20`, rank 0 really
   did run 20/device while rank 1 ran 10.
8. `callbacks.py` `on_train_epoch_end` was `@rank_zero_only` while calling
   `pl_module.log(on_epoch=True)`. Changed to `trainer.is_global_zero` +
   `log(rank_zero_only=True)`. **This was first believed to be the cause of the hang
   and it was not** -- see bug 7. Kept as defensive hygiene; it is not the fix.

## 2-GPU DDP (measured 2026-12-06)

**Throughput.** 2.57 s/step steady-state on 2x A6000 at 4/device vs 4.83 s/step on
one GPU: a 1.88x speedup, close to ideal. Measured from periodic.ckpt write
intervals (100 steps apart), discarding the first two warmup intervals.

**The WORLD_SIZE fix works.** Both ranks now resolve 4/device, register cleanly,
restore from checkpoint, and train with no NCCL/watchdog signature. See bug 7.

**VERIFIED: epoch-boundary survival.** An epoch completed under 2-GPU DDP at
global_step 7600: `epoch` 14 -> 15, `epoch_progress.completed` 14 -> 15,
`batch_progress.current` reset (new epoch began, 105 batches in), training continued,
and zero NCCL / Watchdog / Traceback signatures in the log. `on_train_epoch_end`
runs on both ranks without desyncing. This is the condition the old hang failed.

(Mid-epoch resume behaviour is inconsistent between attempts and was NOT worth
chasing: the 7100 resume appeared to restart the epoch near batch 0, the 7500 resume
restored its position and finished the epoch ~100 steps later. Either way global_step
advances monotonically and max_steps is what binds, so training progress is not lost.
Do not rely on "steps since resume" to predict an epoch boundary -- read
`fit_loop.epoch_progress.completed` from the checkpoint instead.)

**NEW BLOCKER: a single-rank OOM DEADLOCKS the job under DDP.** When rank 1 OOMed,
rank 1 parked in `futex_do_wait` still holding 48 GB and rank 0 spun at ~87% CPU in
an NCCL busy-wait. **Neither process exited**, so the wrapper never saw an exit code
and could not restart; the job sat dead with both GPUs held (confirmed: zero
checkpoint progress for 8.5 min, killed manually).

This matters more than the 1.88x: on one GPU an OOM is a ~30s restart, but on two it
is an indefinite hang. Mitigated by a **hang watchdog** added to
`scripts/train_resilient.sh`: if no `periodic*.ckpt` write happens for `HANG_SECONDS`
(default 1200), it SIGTERMs then SIGKILLs the rank-0 process and its descendants.
Because a watchdog kill surfaces as rc 143 -- which the wrapper would otherwise read
as a deliberate Ctrl-C -- a flag file disambiguates it into a restartable rc 1.
Verified synthetically (hung stand-in process -> detected, killed, rc 143 -> 1).
The watchdog arms only after `HANG_GRACE` (default 1200s) and only when
`ckpt_every_n_steps` is enabled, since it measures progress by checkpoint mtime.

**The watchdog had two bugs of its own, found when it first fired for real
(2026-12-06 11:22).** It killed rank 0 and released GPU 0, but left 25 orphaned
rank-1 processes holding 42.8 GB on GPU 1, and the next attempt started into an
occupied GPU. Causes:

1. It killed only `pgrep -P $TRAIN_PID` (direct children). Once rank 0 dies,
   Lightning's rank>0 children are re-parented to init and `pgrep -P` can no
   longer see them. Now the FULL descendant tree is captured *while rank 0 is
   still alive*, via a recursive `descendants()`.
2. The main loop killed the watchdog subshell as soon as `wait` returned, which
   cut off the `sleep 30; kill -KILL` escalation mid-sleep -- so a
   SIGTERM-resistant rank survived. The loop now `wait`s for the watchdog when
   the hung flag is set instead of killing it.

Also added `wait_for_gpus_free()`, which blocks (bounded at 180s, then warns)
until no process matching this run's `--config` is left, so a restart can never
begin into memory the previous attempt never released.
Both fixes verified synthetically: a 5-process tree with a SIGTERM-ignoring
parent -> all 5 dead, parent reaped by SIGKILL (rc 137), rc mapped to 1.

**First measured OOM cycle on 2 GPUs (provisional -- ONE cycle, do not treat as
settled):**

| | |
|---|---|
| productive | 09:54:34 -> ~11:06:52 = 72 min, 3.23 s/step |
| deadlock before watchdog fired | ~16 min (941s threshold + poll interval) |
| cycle | 88 min, duty ~82% |
| effective | ~3.94 s/step vs 5.45 single-GPU => ~1.38x net |
| ETA at that rate | ~15 days vs ~21 single-GPU |

Most of the lost 18% was watchdog latency, not the OOM. IMPLEMENTED: the
watchdog now scans the training log (only the bytes added since the last poll,
so it stays cheap over weeks) and, when an `OutOfMemoryError` is newer than the
last checkpoint write, drops the kill threshold from `HANG_SECONDS` to
`OOM_HANG_SECONDS` (240s). Expected duty ~82% -> ~94%.

It also no longer uses a blanket `sleep HANG_GRACE` before arming. It arms as
soon as THIS attempt writes a checkpoint -- far more precise -- and falls back to
HANG_GRACE only for a hang that happens before the first checkpoint. Staleness is
measured from max(last checkpoint, attempt start), so a checkpoint left by a
PREVIOUS attempt cannot be mistaken for progress. Poll interval 60s -> 30s.

Verified on three cases with compressed timings: OOM in log -> fires at the fast
threshold; no OOM -> fires at the plain one; stale previous-attempt checkpoint ->
does not arm on it, falls back to grace, then measures from attempt start.

The wrapper lives at `scripts/train_resilient.sh` (tracked). The old gitignored
copy under `logs/` has been deleted.

**OOM fast-path measured live (2026-12-06 13:21-13:26), one cycle:**

```
13:21:54  last checkpoint
13:25:57  HUNG: OOM then no checkpoint write for 243s (limit 240s) -- killing
13:26:27  escalation done, exit rc=1   (exactly the 30s SIGTERM->SIGKILL window)
13:26:57  attempt 1 resuming
```

Dead time per OOM cycle **986s -> 303s** (the 12:05-12:21 cycle, same hardware,
same failure, without the fast path, took 16m26s). Duty ~82% -> **~92%**,
against the ~94% predicted. Effective ~3.03 s/step vs 5.45 single-GPU =>
**~1.80x net**, up from 1.38x; ETA ~11.4 days vs ~21.

Caveats: ONE cycle each side, and the productive rate (~2.8 s/step here) varies
with where validation falls. Do not treat as settled.

TRAP WHEN WATCHING THIS: the escalation deliberately takes 30s, so for ~30s
after the HUNG line there are 0 matching processes AND a GPU still holding
memory. That is mid-teardown, not a failure -- wait for the `exit rc=` line
before concluding anything.

**Threshold margins (why the fast path cannot kill a healthy run).** Training
legitimately stops checkpointing during a dataset cache rebuild / validation:
measured gap **319s** (15:25:55 -> 15:31:14), with both GPUs fluctuating
normally and memory LOW (15GB/9GB) -- nothing like the deadlock signature of one
GPU pinned at ~48GB/0% and the other at a constant 100%.

319s is under HANG_SECONDS (900) but OVER OOM_HANG_SECONDS (240). That is safe
only because the fast path requires an `OutOfMemoryError` NEWER than the last
checkpoint, and a CUDA OOM here always propagates out of training_step and kills
the rank -- there is no retry-on-OOM anywhere in this stack. So "fresh OOM in the
log" implies "the job is already dead". If anyone ever adds OOM-retry logic, this
assumption breaks and the fast path must be reconsidered.

The opposite ordering is harmless: if a rank OOMs and the survivor still manages
one more checkpoint before deadlocking, `oom_at < ref` and the fast path simply
does not engage, falling back to 900s. Slower, never wrong.

RULE OF THUMB: keep HANG_SECONDS at roughly 3x the longest legitimate
no-checkpoint gap you have observed. **These gaps GROW as the run proceeds** --
measured 319s, then 407s, then 432s within a few hours -- so this is not a
set-and-forget number. The script default is now 1800; the live run was launched
with an explicit 900, which had fallen to a ~2.1x margin.

NOTE: the live run must be RELAUNCHED to pick up a new HANG_SECONDS -- the value
is read once at wrapper start, and an OOM restart reuses the running wrapper. Do
the relaunch at an OOM restart so it costs nothing extra.

**Recommendation is NOT yet settled.** 2 GPUs are 1.88x faster per step but double
the OOM exposure per unit time, and each OOM now costs a watchdog timeout
(HANG_SECONDS) instead of ~30s. Whether that nets out ahead of the single-GPU run
needs an effective-rate measurement over several OOM cycles -- do not declare a
winner from one window (the batch-4-vs-5 mistake, above).

## Failure mode #4: unused parameters under plain `ddp` (2026-12-06 17:32)

Not an OOM. Rank 0 died with a Python traceback:

    RuntimeError: It looks like your LightningModule has parameters that were
    not used in producing the loss returned by training_step. ... set
    `strategy='ddp_find_unused_parameters_true'`

raised from `DistributedDataParallel._pre_forward` -> `reducer._rebuild_buckets()`.

WHY IT IS DATA-DEPENDENT -- IDENTIFIED FROM SOURCE (corrects my first guess).
My initial attribution to the per-batch sigma draw / noised-coordinate graph
rebuild was WRONG. The real mechanism is in `net/model.py`: it holds one
encoder PER ENTITY TYPE in three nn.ModuleDicts (`node_encoders`,
`distance_encoders`, `chemistry_encoders`), and both embedding loops iterate
only over the types present in the batch --

    node_names = {idx_to_name[idx.item()] for idx in data.node_entity.unique()}
    ...
    if not node_mask.any(): continue

-- so any entity type absent from a batch has its encoder skipped entirely and
its parameters receive no gradient.

WHICH TYPE -- NOT ESTABLISHED, and my first arithmetic was wrong. Candidates
are the types that exist only for ligands split into >=2 (or >=3) fragments:
ligand_anchor(1), ligand_dummy(2), ligand_torsional_bond(3),
fragment_triangulation(4), ligand_anchor_dummy(5); plus inter_complex, whose
edges can vanish when a high sigma scatters the ligand past the pocket cutoff.

MEASURED (400 random train ligands, nice'd, 2026-12-06): 3.25% have ZERO
torsional bonds, 95% CI [1.5%, 5.0%] -- my predicted 6% is outside that CI.
P(all-rigid batch of 4) = 1 in ~900k batches, vs 1 in ~73k observed: the
all-rigid route is ~12x too rare to be the sole explanation. Ligands with <=1
torsional bond are 8% of the sample -> 1 in ~24k batches for any entity type
requiring >=3 fragments, which IS the right order. Torsional-bond histogram
of the sample: {0:13, 1:19, 2:27, 3:39, 4:40, 5:26, 6:43, 7:26, ...}.
Reproduce with $CLAUDE_JOB_DIR/tmp/frag_frac.py (reads data/pdbbind/*-set).

TO SETTLE IT: one run with TORCH_DISTRIBUTED_DEBUG=DETAIL, which makes DDP
name the unused parameters. Costs throughput, so it is not on by default.

COST OF THE FIX -- MEASURED (2026-12-06 18:13-18:53, 8 consecutive 100-step
checkpoint intervals, no OOM or restart in the window):

    433s  262s  266s  291s  261s  259s  295s  380s
    MIN 2.59 s/step   MEDIAN 2.66   MAX 4.33
    baseline under plain `ddp`: 2.57 s/step steady
    -> +1% at the minimum, +3.5% at the median

find_unused_parameters is effectively free here. The spread is validation and
cache-rebuild cycles, not DDP overhead -- which is why MIN, not the mean, is
the comparable figure (the 2.57 baseline was derived the same way).

DO NOT measure this with (global_step delta)/(wall-clock): a first attempt gave
6.03 s/step because an OOM-kill-restart cycle and a validation pass both landed
inside the window. That number says nothing about DDP overhead.

THE FIX DOES NOT DEPEND ON THIS. find_unused_parameters handles any unused
set, so the diagnosis is for understanding, not correctness.

NOT A MODEL BUG. This is inherent to a heterogeneous-graph model with
per-entity encoders; find_unused_parameters is the intended remedy, not a
workaround. Note it also means the 1-GPU runs are unaffected in correctness,
only in that they never trip the assertion.

IMPACT. Killing one rank deadlocks the survivor in a NCCL spin, identical in
symptom to the single-rank OOM: one GPU near-idle, the other pinned at 100%,
no further checkpoint writes. The OOM fast-path does NOT cover it (no
`OutOfMemoryError` in the log), so recovery falls back to the plain
HANG_SECONDS=1800 threshold -- ~30 min lost per occurrence rather than ~5.

FIX. `strategy: ddp_find_unused_parameters_true` in `local_2gpu_ddp.yaml` and
`slurm.yaml` (commit 1bc3212). Cannot occur on 1 GPU, where strategy is `auto`.
Gradients for parameters that ARE used are unchanged, so this does not alter
the optimisation; the cost is an autograd-graph walk per iteration.

STILL OPEN -- worth understanding, not just suppressing: *which* parameters go
unused, and on what inputs. `TORCH_DISTRIBUTED_DEBUG=DETAIL` makes DDP name
them in the log, at a throughput cost, so it is not on by default. Seen once
so far; frequency unknown.

## Handing a config change over to a live run -- DO NOT SIGTERM the trainer

`kill -TERM` on the trainer makes the wrapper's main loop see rc=143, which it
treats as a deliberate user interrupt:

    === interrupted (rc=143), not restarting ===

and the loop EXITS. This is correct behaviour for a Ctrl-C, and it is how the
watchdog path differs: the watchdog touches `$HUNG_FLAG` first, and the main
loop then rewrites rc to 1 so the restart proceeds. Two safe options:

  1. `touch logs/.hung_<wrapper_pid>` BEFORE killing the tree, or
  2. kill the tree, let the wrapper exit, and relaunch it by hand.

Burned once on 2026-12-06 at 17:38 (cost: one manual relaunch, no lost steps --
the resume is from the last periodic checkpoint either way).

## Overnight run, 13 OOM cycles (2026-12-06 17:40 -> 2026-12-07 10:29)

First long unattended stretch after the WORLD_SIZE and DDP fixes. 16.8h,
global_step 14,600 -> 32,000 (17,400 steps), epoch 29 -> 65.

**The DDP fix holds.** Zero `not used in producing the loss` aborts in 17,400
steps, against one within the 14,600 steps before the fix. 13 restarts, ALL
of them OOM, all self-recovered with no human intervention.

**OOM cadence (13 complete cycles):**

    productive window   min 17m   median 52m   max 180m   mean 69m
    attempt duration    min 21m   median 57m   max 3.1h
    hang-detect latency min 240s  max 268s  (OOM fast-path threshold = 240s)

The fast-path fires tightly and reliably: every one of the 13 detections landed
within 28s of the 240s threshold. No false positives on a healthy run, and the
plain 1800s threshold was never reached.

**DUTY IS 75%, NOT THE ~92% ESTIMATED FROM ONE CYCLE.** That earlier figure
came from a single favourable cycle and was too optimistic; this supersedes it.

    elapsed                       16.8h
    pure compute @2.59 s/step     12.5h
    non-compute                    4.3h  = 26% of wall-clock
    per OOM cycle                  20 min non-compute

**Where the 20 min/cycle goes -- only partly attributed:**

    hang detect        4.3 min   definitely OOM overhead
    restart gap        1.0 min   definitely OOM overhead (30s wait + spawn)
    remainder         ~15 min    NOT SEPARATED: cache rebuild + validation

Only ~5.3 min/cycle (~7% of wall-clock) is provably OOM-recovery cost. The
~15 min remainder mixes per-restart cache rebuild (which IS caused by the OOM)
with validation cycles (which would run anyway at val_cycles: 2, ~18 times over
these 36 epochs). Do not attribute the whole 26% to the OOM.

TO SEPARATE THEM, the cheap experiment is: record the wall-clock from an
`=== attempt N ===` line to the first `periodic.ckpt` write after it. That is
pure restart overhead with no validation in it. The train log is NOT timestamped,
so this needs either a timestamping wrapper on stdout (`ts`, or
`awk '{print strftime("%H:%M:%S"), $0}'`) or a watcher sampling the ckpt mtime.
If the rebuild turns out to dominate, persisting the dataset cache across
restarts is the single highest-value throughput fix available -- bigger than
anything left in the model.

**ETA at the measured effective rate (3.46 s/step incl. all dead time):**
304,691 steps remain to max_steps 336,691 -> ~12.2 days. This assumes the OOM
rate holds; 13 cycles is the longest sample taken so far, and the windows range
over an order of magnitude (17m to 180m), so treat it as indicative. It is a
step-count projection only and says NOTHING about convergence.

## The comparison target is weak

The released checkpoint records `monitor: loss_val/total`, `val_cycles: 2`,
`batch_size: 10` -- all matching the harness used here -- and `best_model_score
1.8622`. But measured on `pdbbind-core` the released weights score **1.3960 +/- 0.0366
raw (n=5)** and **1.1895 +/- 0.0183 EMA (n=3)**, loading `strict=True` with zero
missing/unexpected keys.

The 0.47 gap is UNEXPLAINED. Ruled out: a `data.py:665` random-split fallback (that
branch reads `self.train_dataset` before it is assigned -> `AttributeError`, i.e. dead
code here, though the older `alphadock` codebase may have differed). The datafronts
serialise as `None`, so nothing records which val set produced 1.8622.

### The "1.33x dataset gap" is REFUTED (2026-12-07)

An earlier note claimed upstream logged 637 steps/epoch vs 479 here, implying a
training set ~1.33x larger (~25,480 vs 19,158). Both legs of that fail.

**1. Our dataset matches the paper exactly.** arXiv 2511.04854v2 (ICLR 2026),
Sec. 3.1: "We use PDBBind v2020 ..., a curated set of 19,443 protein-ligand
complexes ..., as our training set", and "just 19k training data-points". Our
directories decompose to precisely that figure:

    general-set 14,108 + refined-set 5,050            = 19,158  <- we train on this
                                       + core-set 285 = 19,443  <- the paper's number

We train on 19,158 and hold out the 285-entry core set for validation, which is
what you must do. There is no missing third of the data.

**2. The 637 figure is an AVERAGE, not a per-epoch count, so nothing can be
inferred from it.** The released checkpoint has global_step 326,144 with
epoch_progress completed=511, started=512, and batch_progress.current=361. If
epochs had a constant length S, then 511*S + 361 = 326,144, giving S = 637.540
-- not an integer. No integer fits:

    S=637 -> 325,868 (off by -276)   S=638 -> 326,379 (+235)   S=639 -> 326,890 (+746)

637.0 is just 326,144/512. The released run had variable epoch lengths (restarts
and mid-epoch resumes, exactly as ours does), so dividing total steps by epochs
does NOT recover samples-per-epoch. The whole inference was unsound.

### What the released checkpoint actually records

Read WITHOUT executing the pickle (it references `alphadock`, which is not
installed): unzip `archive/data.pkl` and unpickle with a custom Unpickler whose
`find_class` returns a stub and whose `persistent_load` returns None. Safe, and
it works around the missing module.

    global_step 326,144   epoch 511 (512 started)   max_steps 336,691
    datamodule: batch_size 10 (PER-DEVICE, post-scaling), cache_factor 2,
                cache_cycles 8, num_workers 9, seed 0
    batch_progress.total.processed == global_step  -> accum_grad_batches = 1
    val_loop.batch_progress.total = 35

**Effective batch: ours matches the artifact.** Paper says 4x A100 80GB via DDP,
so 10/device x 4 x accum 1 = 40. Ours is 4/device x 2 GPUs x accum 5 = 40. The
`local_2gpu_ddp.yaml` comment "effective batch 40, as released" is correct.

**The paper and the released artifact disagree with each other** -- not with us.
Paper: "batch size of 32", "maximum of 256 epochs". Artifact: effective 40, 512
epochs. `slurm.yaml` says batch_size 64 / max_epochs 256, matching neither. The
shipped config is not what produced the release.

**The release came from a different codebase.** The checkpoint unpickles to
`alphadock`, a predecessor of this repo. That, not a data difference, is the
most likely source of residual behavioural gaps.

**Corroboration for the 1.8622 mystery:** the released val loop ran 35 batches.
With the 285-entry core set at 10/device on 4 ranks that would be 8. No
plausible batch/world-size combination yields 35 from 285, so the release
validated on a set that is NOT pdbbind-core -- independent support for the
conclusion below.

**Paper hyperparameters that DO match slurm.yaml:** AdamW, weight decay 0.1,
LR 1e-6 cold -> 1e-4 max (warmup 16 epochs) -> 1e-5 annealed.

**Recommendation:** do not target 1.8622 -- it cannot be reconstructed from the
artifact. Benchmark against the released checkpoint's measured behaviour
(1.3960 raw / 1.1895 EMA on pdbbind-core), same harness both sides.

## Throughput

4.29 s/step within-epoch; ~4.54 s/step including validation; ~15% crash overhead.
=> **~20 days** for 336,691 steps on one GPU. Working 2-GPU DDP would be ~10.
