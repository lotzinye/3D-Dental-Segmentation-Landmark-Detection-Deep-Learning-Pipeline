"""
make_splits.py
--------------
Generate train / val / test split files for the Teeth3DS dataset.

Split sizes  (matching the user's specification):
    train : 1 200 scans  (used for both segmentation and landmark training)
    val   :   240 scans
    test  :   remaining scans (≈ 360 for a 1 800-scan dataset)

Each output file contains one scan stem per line, e.g.:
    01F4JV8X_upper
    01F4JV8X_lower
    ...

Usage:
    python splits/make_splits.py \
        --data-root /tc1home/FYP/lotz0001/data/teeth3ds \
        --out-dir   splits \
        --train     1200 \
        --val       240 \
        --seed      42

The script discovers scans as every directory under data-root that contains
at least one .obj + matching .json file (the FDI annotation).  Scans with a
_kpt.json file (needed for landmark training) are listed separately so you
can verify coverage.
"""

import argparse
import random
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Generate Teeth3DS train/val/test splits")
    p.add_argument("--data-root", required=True,
                   help="Root directory of the Teeth3DS dataset")
    p.add_argument("--out-dir",   default="splits",
                   help="Directory where train.txt / val.txt / test.txt are written")
    p.add_argument("--train",     type=int, default=1200,
                   help="Number of scans in the training split (default 1200)")
    p.add_argument("--val",       type=int, default=240,
                   help="Number of scans in the validation split (default 240)")
    p.add_argument("--seed",      type=int, default=42,
                   help="Random seed for reproducible splits")
    return p.parse_args()


def main():
    args    = parse_args()
    root    = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Discover all valid scan stems (require .obj + .json pair)
    # ------------------------------------------------------------------
    stems = []
    for obj_path in sorted(root.rglob("*.obj")):
        ann_path = obj_path.with_suffix(".json")
        if ann_path.exists():
            stems.append(obj_path.stem)   # e.g. "01F4JV8X_upper"

    if not stems:
        raise FileNotFoundError(
            f"No (OBJ + JSON) pairs found under {root}. "
            "Check your --data-root path."
        )

    # Remove duplicates and sort for determinism before shuffling
    stems = sorted(set(stems))
    total = len(stems)
    print(f"Found {total} scans under {root}")

    n_train = args.train
    n_val   = args.val
    n_test  = total - n_train - n_val

    if n_test < 0:
        raise ValueError(
            f"Not enough scans: found {total} but requested "
            f"train={n_train} + val={n_val} = {n_train + n_val}."
        )

    # ------------------------------------------------------------------
    # Shuffle and split
    # ------------------------------------------------------------------
    rng = random.Random(args.seed)
    rng.shuffle(stems)

    train_stems = stems[:n_train]
    val_stems   = stems[n_train:n_train + n_val]
    test_stems  = stems[n_train + n_val:]

    # ------------------------------------------------------------------
    # Write split files
    # ------------------------------------------------------------------
    for name, split in [("train", train_stems), ("val", val_stems), ("test", test_stems)]:
        out_path = out_dir / f"{name}.txt"
        out_path.write_text("\n".join(split) + "\n")
        print(f"  {name:5s}: {len(split):4d} scans  ->  {out_path}")

    # ------------------------------------------------------------------
    # Landmark coverage check
    # ------------------------------------------------------------------
    kpt_stems = {p.stem.replace("_kpt", "") for p in root.rglob("*_kpt.json")}
    train_with_kpt = sum(1 for s in train_stems if s in kpt_stems)
    val_with_kpt   = sum(1 for s in val_stems   if s in kpt_stems)
    test_with_kpt  = sum(1 for s in test_stems  if s in kpt_stems)
    print(f"\nLandmark (_kpt.json) coverage:")
    print(f"  train: {train_with_kpt}/{len(train_stems)}")
    print(f"  val  : {val_with_kpt}/{len(val_stems)}")
    print(f"  test : {test_with_kpt}/{len(test_stems)}")

    if train_with_kpt < n_train * 0.5:
        print("\n  WARNING: fewer than 50% of training scans have _kpt.json files.")
        print("  Landmark training will only use scans that have _kpt.json.")


if __name__ == "__main__":
    main()
