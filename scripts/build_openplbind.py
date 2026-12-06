#!/usr/bin/env python3
"""Build ``data/openplbind/train-set/`` as a filtered symlink view of the raw
OpenPLBind v2 ``structures/`` release.

The raw release ships 4039 complexes, not all of which are usable for training
or safe to train on. This script applies four filters and records a per-entry
disposition in ``train-set.manifest.tsv`` so every exclusion stays auditable:

  1. has ``*_ligand.sdf``      -- 923 entries ship a coordinates-only ligand
                                  .cif/.pdb with no bond block, so there is no
                                  safe SDF conversion.
  2. has ``*_pocket.pdb``      -- required by the experiment's ``pdb_regex``.
  3. not in PoseBusters-308    -- benchmark hygiene (7JG0, 7P5T, 8D19).
  4. ligand heavy atoms >= 8   -- excludes crystallization-buffer artifacts
                                  (b-mercaptoethanol 4 HA, arsenate 5 HA,
                                  3-hydroxypropanoic acid 6 HA) rather than
                                  genuine ligands.

With the defaults this yields 2968 complexes. See
``conf/experiments/openplbind.yaml`` for the full accounting and for the two
caveats that survive filtering (PROTAC-scale ligands; incremental sequence-level
overlap with PoseBusters-308).

Usage::

    python scripts/build_openplbind.py                 # rebuild in place
    python scripts/build_openplbind.py --dry-run       # report, change nothing
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PB308 = Path(__file__).resolve().parent / "posebusters_308_ids.txt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data",
                   help="directory holding openplbind/ (default: <repo>/data)")
    p.add_argument("--pb308", type=Path, default=DEFAULT_PB308,
                   help="PoseBusters-308 pdb id list, one lowercase id per line")
    p.add_argument("--min-heavy-atoms", type=int, default=8,
                   help="drop ligands with fewer heavy atoms (default: 8)")
    p.add_argument("--dry-run", action="store_true",
                   help="report the filter tally without touching the tree")
    return p.parse_args()


def disposition(entry: Path, pb308: set[str], min_heavy: int) -> str:
    """Return 'KEEP', or the reason this complex is excluded."""
    if not list(entry.glob("*_ligand.sdf")):
        return "no_ligand_sdf"
    if not list(entry.glob("*_pocket.pdb")):
        return "no_pocket_pdb"
    if entry.name.lower() in pb308:
        return "posebusters_308"
    meta = list(entry.glob("*_metadata.json"))
    if not meta:
        return "no_metadata"
    try:
        heavy = json.loads(meta[0].read_text())["counts"]["ligand"]["heavy_atoms"]
    except (ValueError, KeyError) as exc:
        return f"bad_metadata:{type(exc).__name__}"
    if heavy < min_heavy:
        return f"ligand_lt_{min_heavy}_heavy_atoms"
    return "KEEP"


def swap_in(dest: Path, keep: list[str]) -> None:
    """Build the symlink view beside `dest`, then move it into place."""
    staging, retired = dest.with_suffix(".new"), dest.with_suffix(".old")
    for scratch in (staging, retired):
        if scratch.exists():
            for link in scratch.iterdir():
                link.unlink()
            scratch.rmdir()
    staging.mkdir(parents=True)
    for name in keep:
        (staging / name).symlink_to(Path("../structures") / name)
    if dest.exists():
        dest.rename(retired)
    staging.rename(dest)
    if retired.exists():
        for link in retired.iterdir():
            link.unlink()
        retired.rmdir()


def main() -> None:
    args = parse_args()
    root = args.data_root / "openplbind"
    src, dest = root / "structures", root / "train-set"
    if not src.is_dir():
        raise SystemExit(f"no raw release at {src} -- extract OpenPLBind v2 there first")

    pb308 = {line.strip().lower() for line in args.pb308.read_text().splitlines() if line.strip()}
    if len(pb308) != 308:
        raise SystemExit(f"expected 308 PoseBusters ids in {args.pb308}, got {len(pb308)}")

    rows = [(e.name, disposition(e, pb308, args.min_heavy_atoms))
            for e in sorted(src.iterdir()) if e.is_dir()]
    tally = collections.Counter(reason for _, reason in rows)
    keep = [name for name, reason in rows if reason == "KEEP"]

    print(f"source entries : {len(rows)}")
    for reason, count in tally.most_common():
        print(f"  {reason:32s} {count:5d}")
    if args.dry_run:
        print(f"\n--dry-run: would link {len(keep)} entries into {dest}")
        return

    swap_in(dest, keep)
    manifest = root / "train-set.manifest.tsv"
    with manifest.open("w") as fh:
        fh.write("pdb_id\tdisposition\n")
        for name, reason in rows:
            fh.write(f"{name}\t{reason}\n")

    print(f"\ntrain-set      : {len(list(dest.iterdir()))} symlinks -> {dest}")
    print(f"manifest       : {manifest}")


if __name__ == "__main__":
    main()
