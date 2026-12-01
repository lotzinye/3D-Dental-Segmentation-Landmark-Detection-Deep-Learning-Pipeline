"""
prepare_dataset.py
------------------
Validates the Teeth3DS + 3DTeethLand dataset layout and prints a summary.

Expected layout (manually extracted by the user):

    data/
    ├── upper/
    │   └── {PATIENT_ID}/
    │       ├── {ID}_upper.obj        (mesh from Teeth3DS)
    │       └── {ID}_upper.json       (per-vertex FDI segmentation labels)
    ├── lower/
    │   └── {PATIENT_ID}/
    │       ├── {ID}_lower.obj
    │       └── {ID}_lower.json
    ├── 3DTeethLand_landmarks_train/
    │   ├── upper/{ID}/{ID}_upper__kpt.json   (note: double underscore)
    │   └── lower/{ID}/{ID}_lower__kpt.json
    └── 3DTeethLand_landmarks_test/
        ├── upper/{ID}/{ID}_upper__kpt.json
        └── lower/{ID}/{ID}_lower__kpt.json

Run with:
    python data/prepare_dataset.py
    python data/prepare_dataset.py --verbose   # show per-file warnings
"""

import argparse
import json
import sys
from pathlib import Path


# ── validation constants ──────────────────────────────────────────────────────
REQUIRED_SCAN_KEYS = {"labels", "instances", "jaw"}
REQUIRED_KPT_KEYS  = {"objects", "description"}
VALID_JAWS         = {"upper", "lower"}
VALID_KPT_CLASSES  = {"Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint", "Cusp"}

DATA_DIR = Path(__file__).parent

# Scan data roots: data/upper/ and data/lower/
SCAN_ROOTS = {
    "upper": DATA_DIR / "upper",
    "lower": DATA_DIR / "lower",
}

# Landmark roots (train + test, both jaws)
KPT_ROOTS = [
    DATA_DIR / "3DTeethLand_landmarks_train",
    DATA_DIR / "3DTeethLand_landmarks_test",
]


# ── JSON validation ───────────────────────────────────────────────────────────

def validate_scan_json(json_path: Path) -> list:
    errors = []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"Cannot parse JSON: {e}"]
    for key in REQUIRED_SCAN_KEYS:
        if key not in data:
            errors.append(f"Missing key '{key}'")
    if "jaw" in data and data["jaw"] not in VALID_JAWS:
        errors.append(f"Invalid jaw value '{data['jaw']}'")
    if "labels" in data and "instances" in data:
        if len(data["labels"]) != len(data["instances"]):
            errors.append(
                f"labels length ({len(data['labels'])}) != "
                f"instances length ({len(data['instances'])})"
            )
    return errors


def validate_kpt_json(json_path: Path) -> list:
    errors = []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"Cannot parse JSON: {e}"]
    for key in REQUIRED_KPT_KEYS:
        if key not in data:
            errors.append(f"Missing key '{key}'")
    if "objects" in data:
        for i, obj in enumerate(data["objects"]):
            if "class" not in obj:
                errors.append(f"Object {i} missing 'class'")
            elif obj["class"] not in VALID_KPT_CLASSES:
                errors.append(f"Object {i} unknown class '{obj['class']}'")
            if "coord" not in obj or len(obj.get("coord", [])) != 3:
                errors.append(f"Object {i} missing/invalid 'coord'")
    return errors


# ── build a lookup: patient_id -> kpt_file path ───────────────────────────────

def build_kpt_lookup() -> dict:
    """Return {(patient_id, jaw): Path} across all landmark roots."""
    lookup = {}
    for kpt_root in KPT_ROOTS:
        if not kpt_root.exists():
            continue
        for jaw in ("upper", "lower"):
            jaw_dir = kpt_root / jaw
            if not jaw_dir.exists():
                continue
            for patient_dir in jaw_dir.iterdir():
                if not patient_dir.is_dir():
                    continue
                pid = patient_dir.name
                kpt_file = patient_dir / f"{pid}_{jaw}__kpt.json"
                if kpt_file.exists():
                    lookup[(pid, jaw)] = kpt_file
    return lookup


# ── main validation ───────────────────────────────────────────────────────────

def scan_dataset(verbose: bool = False) -> None:
    # Check that at least one scan root exists
    any_root = any(r.exists() for r in SCAN_ROOTS.values())
    if not any_root:
        print("\n[ERROR] Neither data/upper/ nor data/lower/ found.")
        print("  Please extract the dataset first — see data/README_DATA.md")
        sys.exit(1)

    kpt_lookup = build_kpt_lookup()

    total_scans    = 0
    total_with_kpt = 0
    total_errors   = 0
    missing_json   = []
    missing_kpt    = []

    for jaw, scan_root in SCAN_ROOTS.items():
        if not scan_root.exists():
            if verbose:
                print(f"[INFO] {scan_root} not found — skipping {jaw}")
            continue

        for patient_dir in sorted(scan_root.iterdir()):
            if not patient_dir.is_dir():
                continue
            pid = patient_dir.name
            obj_file  = patient_dir / f"{pid}_{jaw}.obj"
            json_file = patient_dir / f"{pid}_{jaw}.json"

            if not obj_file.exists():
                continue  # patient dir exists but no obj — skip silently

            total_scans += 1

            # Validate segmentation JSON
            if json_file.exists():
                errs = validate_scan_json(json_file)
                if errs and verbose:
                    for e in errs:
                        print(f"  [WARN] {json_file.name}: {e}")
                total_errors += len(errs)
            else:
                missing_json.append(json_file.name)
                if verbose:
                    print(f"  [WARN] Missing seg JSON: {json_file.name}")

            # Check + validate landmark JSON
            kpt_file = kpt_lookup.get((pid, jaw))
            if kpt_file:
                errs = validate_kpt_json(kpt_file)
                if errs and verbose:
                    for e in errs:
                        print(f"  [WARN] {kpt_file.name}: {e}")
                total_errors += len(errs)
                total_with_kpt += 1
            else:
                missing_kpt.append(f"{pid}_{jaw}__kpt.json")

    # ── summary ───────────────────────────────────────────────────────────────
    kpt_roots_found = [str(r) for r in KPT_ROOTS if r.exists()]

    print()
    print("=" * 60)
    print("  Dataset summary")
    print("=" * 60)
    print(f"  Scan roots        : data/upper/  data/lower/")
    print(f"  Landmark roots    : {len(kpt_roots_found)} found")
    print(f"  Scans found       : {total_scans}")
    print(f"  With landmarks    : {total_with_kpt}  /  {total_scans}")
    print(f"  Validation errors : {total_errors}")

    if missing_json:
        print(f"\n  Missing seg JSON ({len(missing_json)}):")
        for p in missing_json[:5]:
            print(f"    {p}")
        if len(missing_json) > 5:
            print(f"    ... and {len(missing_json) - 5} more")

    if missing_kpt and verbose:
        print(f"\n  Scans without landmark file ({len(missing_kpt)}):")
        for p in missing_kpt[:5]:
            print(f"    {p}")
        if len(missing_kpt) > 5:
            print(f"    ... and {len(missing_kpt) - 5} more")

    print()
    if total_errors == 0:
        print("  [OK] All validated files pass structure checks.")
    else:
        print(f"  [!]  {total_errors} validation warning(s) — re-run with --verbose.")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate the Teeth3DS + 3DTeethLand dataset layout."
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print per-file warnings",
    )
    args = parser.parse_args()
    scan_dataset(verbose=args.verbose)


if __name__ == "__main__":
    main()
