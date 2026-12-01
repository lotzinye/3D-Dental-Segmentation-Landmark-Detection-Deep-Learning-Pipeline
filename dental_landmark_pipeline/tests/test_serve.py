"""CPU API for the PointNet++ baseline. Uses randomly initialised checkpoints, so no weights or data needed."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simple_pipeline"))

import infer  # noqa: E402
import serve  # noqa: E402
from datasets.seg_dataset import _FDI_TO_IDX  # noqa: E402
from models.landmark_model import PointNet2LandmarkModel  # noqa: E402
from models.seg_model import PointNet2SegModel  # noqa: E402


def _sphere_obj(n_lat=40, n_lon=60) -> str:
    """UV sphere (radius 10 mm), ~2.4k vertices with faces, no vn lines (like Teeth3DS)."""
    v = [f"v {10*np.sin(t)*np.cos(p):.4f} {10*np.sin(t)*np.sin(p):.4f} {10*np.cos(t):.4f}"
         for t in np.linspace(0.05, np.pi - 0.05, n_lat) for p in np.linspace(0, 2*np.pi, n_lon, endpoint=False)]
    f = [f"f {i*n_lon+j+1} {(i+1)*n_lon+j+1} {(i+1)*n_lon+(j+1)%n_lon+1}"
         for i in range(n_lat - 1) for j in range(n_lon)]
    return "\n".join(v + f) + "\n"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(0)
    torch.save({"model": PointNet2SegModel(num_classes=17, in_channels=3).state_dict()}, d / "seg.pt")
    torch.save({"model": PointNet2LandmarkModel(num_heads=5, in_channels=6).state_dict()}, d / "lm.pt")
    serve.CKPT_DIR = d
    with TestClient(serve.app) as c:
        yield c


def test_cls_to_fdi_inverts_training_mapping():
    for fdi, cls in _FDI_TO_IDX.items():
        assert infer.cls_to_fdi(cls, "upper" if fdi < 30 else "lower") == fdi
    assert infer.cls_to_fdi(0, "lower") == 0


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and "Not for clinical diagnosis" in r.json()["disclaimer"]


@pytest.mark.parametrize("body, jaw, code", [
    (b"v 0 0 0\n", "middle", 422),   # bad jaw
    (b"", "upper", 422),             # empty upload
    (b"not a mesh\n", "upper", 400),  # no vertices
])
def test_bad_input(client, body, jaw, code):
    r = client.post("/predict", files={"file": ("x.obj", body)}, data={"jaw": jaw})
    assert r.status_code == code


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(serve, "MAX_BYTES", 10)
    r = client.post("/predict", files={"file": ("x.obj", b"v 0 0 0\n" * 5)}, data={"jaw": "upper"})
    assert r.status_code == 413


def test_predict_returns_label_per_vertex(client):
    obj = _sphere_obj()
    r = client.post("/predict", files={"file": ("s.obj", obj.encode())}, data={"jaw": "lower"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["labels"]) == obj.count("\nv ") + 1
    assert set(out["labels"]) <= {0} | {fdi for fdi in _FDI_TO_IDX if fdi > 30}
    assert out["jaw"] == "lower" and out["inference_seconds"] > 0 and "disclaimer" in out
