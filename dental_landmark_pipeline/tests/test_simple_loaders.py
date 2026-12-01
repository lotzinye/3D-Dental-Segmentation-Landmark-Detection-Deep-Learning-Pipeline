"""PointNet++ baseline loaders: face-derived normals and the real 3DTeethLand kpt format. No GPU."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simple_pipeline"))

from datasets.seg_dataset import _parse_obj
from datasets.landmark_dataset import TeethLandmarkDataset, _kpts_by_tooth

# Tetrahedron with outward-facing (counter-clockwise) faces, no "vn" lines, like Teeth3DS.
TETRA = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def test_normals_derived_from_faces_when_obj_has_none(tmp_path):
    p = tmp_path / "t.obj"
    p.write_text(TETRA)
    verts, normals = _parse_obj(p)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    outward = verts - verts.mean(axis=0)
    assert (np.sum(normals * outward, axis=1) > 0).all()


def test_kpt_objects_assigned_to_nearest_tooth():
    verts = np.array([[0, 0, 0], [1, 0, 0], [10, 0, 0], [11, 0, 0], [5, 5, 5]], dtype=np.float32)
    labels = np.array([11, 11, 12, 12, 0])  # last vertex is gingiva and must never win
    kpt = {"objects": [{"class": "Cusp", "coord": [0.2, 0, 0]},
                       {"class": "Cusp", "coord": [0.9, 0, 0]},
                       {"class": "Mesial", "coord": [5, 5, 4.9]},   # nearest vertex is gingiva
                       {"class": "Distal", "coord": [10.5, 0, 0]}]}
    out = _kpts_by_tooth(kpt, verts, labels)
    assert out["11"]["Cusp"] == [[0.2, 0, 0], [0.9, 0, 0]]
    assert "Mesial" in out["11"] or "Mesial" in out["12"]
    assert out["12"]["Distal"] == [[10.5, 0, 0]]
    assert "0" not in out


def test_dataset_reads_double_underscore_kpt_from_separate_root(tmp_path):
    mesh, kpts = tmp_path / "mesh" / "AAA", tmp_path / "kpt" / "AAA"
    mesh.mkdir(parents=True); kpts.mkdir(parents=True)
    (mesh / "AAA_upper.obj").write_text(TETRA)
    (mesh / "AAA_upper.json").write_text(json.dumps({"labels": [11, 11, 11, 11]}))
    (kpts / "AAA_upper__kpt.json").write_text(json.dumps(
        {"objects": [{"class": "Cusp", "coord": [0, 0, 1]}]}))
    ds = TeethLandmarkDataset(root=str(tmp_path / "mesh"), kpt_root=str(tmp_path / "kpt"),
                              npoints=16, augment=False)
    assert len(ds) == 1
    xyz, feats, dist, off, *_ = ds[0]
    assert xyz.shape == (16, 3) and feats.shape == (16, 6)
    assert float(dist[4].min()) == 0.0  # head 4 = Cusp; the landmark sits on a vertex
    assert float(feats[:, :3].abs().sum()) > 0  # normals no longer zero
