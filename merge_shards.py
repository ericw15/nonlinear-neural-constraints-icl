"""Merge sharded neurofeedback runs into the single-run layout.

A sharded run writes each (axis, experiment-range) job into its own subdirectory
`<save_dir>/<shards_subdir>/<name>/` (via `neurofeedback.py --axes ... --out_subdir ...`), each containing
`scores_{axis}.npz`, `hiddens_{axis}.bin` and `metadata.npz`.

Experiments are the leading array axis everywhere, so merging is:
  * `scores_{axis}.npz`  -> np.concatenate along axis 0, ordered by `exp_idx`
  * `hiddens_{axis}.bin` -> byte-wise concatenation in experiment order
  * `metadata.npz`       -> shard metadata with hiddens_shape[0] = total number of experiments

Coverage is verified (the experiments of each axis must be exactly 0..n_exp-1, no gaps or overlaps) before
anything is written, and outputs are written under temporary names then renamed, so an interrupted merge
never leaves a half-written file that looks complete. Depends on NumPy only (no torch).

Usage:
    python merge_shards.py --save_dir results/<model_s>-<model_e>/<dataset> --n_exp 100 \
        --axes lr pcascore_pc1 ... [--shards_subdir shards] [--overwrite]
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np

CHUNK = 64 * 1024 * 1024
BF16_BYTES = 2


def _load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def find_shards(shards_dir: Path, axis: str):
    """Return [(dir, scores_dict)] for every shard dir that holds scores for `axis`, ordered by first exp."""
    found = []
    for d in sorted(p for p in shards_dir.iterdir() if p.is_dir()):
        sp = d / f"scores_{axis}.npz"
        if sp.exists():
            found.append((d, _load_npz(sp)))
    found.sort(key=lambda t: int(t[1]["exp_idx"][0]))
    return found


def check_coverage(axis, shards, n_exp):
    idx = np.concatenate([s["exp_idx"] for _, s in shards]) if shards else np.array([], dtype=int)
    if not np.array_equal(idx, np.arange(n_exp)):
        have = sorted(set(idx.tolist()))
        missing = sorted(set(range(n_exp)) - set(have))
        raise SystemExit(
            f"[{axis}] shards do not cover experiments 0..{n_exp - 1} exactly once "
            f"(found {len(idx)} entries; missing {missing[:10]}{'...' if len(missing) > 10 else ''}; "
            f"duplicates={len(idx) != len(set(idx.tolist()))})")


def merge_scores(axis, shards):
    keys = shards[0][1].keys()
    out = {}
    for k in keys:
        arrs = [s[k] for _, s in shards]
        if any(a.ndim == 0 or a.shape[0] != len(s["exp_idx"]) for a, (_, s) in zip(arrs, shards)):
            # Non-experiment field (e.g. column labels): must agree across shards.
            for a in arrs[1:]:
                if not np.array_equal(a, arrs[0]):
                    raise SystemExit(f"[{axis}] field '{k}' differs between shards")
            out[k] = arrs[0]
        else:
            out[k] = np.concatenate(arrs, axis=0)
    return out


def merge_hiddens(axis, shards, dest: Path, tmp_suffix=".merging"):
    tmp = dest.with_name(dest.name + tmp_suffix)
    with open(tmp, "wb") as out:
        for d, s in shards:
            meta = _load_npz(d / "metadata.npz")
            shape = tuple(int(x) for x in meta["hiddens_shape"])
            if shape[0] != len(s["exp_idx"]):
                raise SystemExit(f"[{axis}] {d.name}: metadata n_exp {shape[0]} != scores {len(s['exp_idx'])}")
            src = d / f"hiddens_{axis}.bin"
            expected = int(np.prod(shape)) * BF16_BYTES
            if src.stat().st_size != expected:
                raise SystemExit(f"[{axis}] {src}: size {src.stat().st_size} != expected {expected}")
            with open(src, "rb") as f:
                shutil.copyfileobj(f, out, CHUNK)
    return tmp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--n_exp", type=int, default=100)
    ap.add_argument("--axes", nargs="+", required=True)
    ap.add_argument("--shards_subdir", default="shards")
    ap.add_argument("--overwrite", action="store_true", help="replace existing merged outputs")
    args = ap.parse_args()

    shards_dir = args.save_dir / args.shards_subdir
    if not shards_dir.is_dir():
        raise SystemExit(f"No shards directory: {shards_dir}")

    # 1. Verify everything before writing anything.
    plan, meta_ref = {}, None
    for axis in args.axes:
        shards = find_shards(shards_dir, axis)
        check_coverage(axis, shards, args.n_exp)
        for d, _ in shards:
            m = _load_npz(d / "metadata.npz")
            ref = {k: m[k] for k in m if k != "hiddens_shape"}
            tail = tuple(int(x) for x in m["hiddens_shape"])[1:]
            if meta_ref is None:
                meta_ref = (ref, tail)
            else:
                same = (set(ref) == set(meta_ref[0]) and tail == meta_ref[1]
                        and all(np.array_equal(ref[k], meta_ref[0][k]) for k in ref))
                if not same:
                    raise SystemExit(f"[{axis}] metadata in {d.name} is inconsistent with other shards")
        plan[axis] = shards

    dests = [args.save_dir / f"{p}_{a}.{e}" for a in args.axes for p, e in (("scores", "npz"), ("hiddens", "bin"))]
    dests.append(args.save_dir / "metadata.npz")
    clash = [d.name for d in dests if d.exists()]
    if clash and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing files in {args.save_dir}: {clash}\n"
                         f"Move them aside or pass --overwrite.")

    # 2. Write.
    for axis, shards in plan.items():
        scores = merge_scores(axis, shards)
        hid_dest = args.save_dir / f"hiddens_{axis}.bin"
        hid_tmp = merge_hiddens(axis, shards, hid_dest)
        os.replace(hid_tmp, hid_dest)
        sc_dest = args.save_dir / f"scores_{axis}.npz"
        sc_tmp = sc_dest.with_name("tmp_" + sc_dest.name)
        np.savez_compressed(sc_tmp, **scores)
        os.replace(sc_tmp, sc_dest)  # scores last: its presence marks the axis as complete
        print(f"[{axis}] merged {len(shards)} shards -> {args.n_exp} experiments")

    ref, tail = meta_ref
    meta = dict(ref)
    meta["hiddens_shape"] = np.array((args.n_exp,) + tail)
    meta_tmp = args.save_dir / "tmp_metadata.npz"
    np.savez_compressed(meta_tmp, **meta)
    os.replace(meta_tmp, args.save_dir / "metadata.npz")
    final_shape = tuple(int(x) for x in meta["hiddens_shape"])
    print(f"Wrote {args.save_dir / 'metadata.npz'} (hiddens_shape={final_shape})")


if __name__ == "__main__":
    main()
