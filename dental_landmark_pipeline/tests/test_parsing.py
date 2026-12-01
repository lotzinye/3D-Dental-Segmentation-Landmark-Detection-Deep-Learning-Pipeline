"""Fast tests, no GPU or weights: OBJ reader and Mesial/Distal split."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "stage1_segmentation"), str(ROOT / "extensions/tgnet_ops")]

from visualize_scan import split_mesial_distal


def test_obj_reader_handles_blank_lines_vt_faces_and_quads(tmp_path):
    gu = pytest.importorskip("gen_utils", reason="needs compiled tgnet_ops")
    p = tmp_path / "x_upper.obj"
    p.write_text("# header\n\nv 0 0 0\nv 1 0 0\n\nv 1 1 0\nv 0 1 0\nvt 0 0\n"
                 "f 1/1 2/1 3/1\nf 1/1/1 2/1/1 3/1/1 4/1/1\nf -4//1 -3//1 -2//1\n")
    feats, mesh = gu.read_txt_obj_ls(str(p), ret_mesh=True)
    assert feats.shape == (4, 6)
    assert np.asarray(mesh.triangles).tolist() == [[0, 1, 2], [0, 1, 2], [0, 2, 3], [0, 1, 2]]


def test_split_mesial_distal_by_quadrant():
    lm = lambda fdi, x: {"class": "MesialDistal", "coord": [x, 0, 0], "score": 1, "fdi_tooth": fdi}
    out = split_mesial_distal([lm(16, 30), lm(16, 20), lm(26, -30), lm(26, -20), lm(11, 5),
                               {"class": "Cusp", "coord": [0, 0, 0], "score": 1, "fdi_tooth": 16}])
    got = {(o["fdi_tooth"], o["class"]): o["coord"][0] for o in out}
    assert got[(16, "Mesial")] == 20 and got[(16, "Distal")] == 30   # right side: smaller x is mesial
    assert got[(26, "Mesial")] == -20 and got[(26, "Distal")] == -30  # left side: larger x is mesial
    assert got[(11, "Mesial")] == 5 and (11, "Distal") not in got     # single prediction -> Mesial only
    assert (16, "Cusp") in got and not any(o["class"] == "MesialDistal" for o in out)
