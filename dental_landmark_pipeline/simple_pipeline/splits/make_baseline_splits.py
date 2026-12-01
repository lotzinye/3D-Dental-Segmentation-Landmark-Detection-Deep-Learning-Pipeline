"""Write PointNet++ baseline splits that never include the 240 scans the transformer was scored on.
Run from dental_landmark_pipeline/."""
import random
from pathlib import Path

data = Path("data")
kpt_stem = lambda p: p.name.split("__kpt.json")[0]
test = sorted({kpt_stem(p) for p in (data / "3DTeethLand_landmarks_test").rglob("*__kpt.json")})
lm_all = sorted({kpt_stem(p) for p in (data / "3DTeethLand_landmarks_train").rglob("*__kpt.json")})

stems = []
for jaw in ("upper", "lower"):
    for d in sorted((data / jaw).iterdir()):
        s = f"{d.name}_{jaw}"
        if (d / f"{s}.obj").exists() and (d / f"{s}.json").exists():
            stems.append(s)
have, test_set = set(stems), set(test)


def split(xs, frac=0.1, seed=42):
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    k = round(frac * len(xs))
    return sorted(xs[k:]), sorted(xs[:k])


# eval_miccai.py scores every kpt file that has a mesh: these 240 are what the transformer's
# reported numbers were measured on, so the baseline must never train on them.
eval_240 = sorted(s for s in lm_all + test if s in have)
held = set(eval_240) | test_set
seg_train, seg_val = split(s for s in stems if s not in held)

out = Path("simple_pipeline/splits")
for name, xs in [("seg_train", seg_train), ("seg_val", seg_val), ("eval_240", eval_240)]:
    (out / f"{name}.txt").write_text("\n".join(xs) + "\n")
for stale in ("test_240", "lm_train", "lm_val"):
    (out / f"{stale}.txt").unlink(missing_ok=True)

assert len(eval_240) == 240 and not (set(seg_train) | set(seg_val)) & held
print("scans with mesh+labels:", len(stems), "| test held out:", len(test),
      "| test scans with meshes:", len(test_set & have))
print("eval_240:", len(eval_240), "| seg train/val:", len(seg_train), len(seg_val))
