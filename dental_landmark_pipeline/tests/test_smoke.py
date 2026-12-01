"""Smoke test: one real scan through the HTTP API. Needs a CUDA GPU and weights (WEIGHTS_DIR).

    WEIGHTS_DIR=<dir> python -m pytest tests -q
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCAN = Path(os.environ.get("SMOKE_SCAN", ROOT / "data/teeth3ds_sample/01F4JV8X/01F4JV8X_upper.obj"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not SCAN.exists(),
                                reason="needs CUDA GPU and sample scan")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import app
    with TestClient(app.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and "Not for clinical diagnosis" in r.json()["disclaimer"]


def test_rejects_bad_input(client):
    assert client.post("/predict", files={"file": ("x.obj", b"v 0 0 0\n")}, data={"jaw": "middle"}).status_code == 422
    assert client.post("/predict", files={"file": ("x.obj", b"")}, data={"jaw": "upper"}).status_code == 422


def test_predict_sample(client):
    data = SCAN.read_bytes()
    n_verts = sum(1 for line in data.splitlines() if line.startswith(b"v "))
    r = client.post("/predict", files={"file": ("scan.obj", data)}, data={"jaw": "upper"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["jaw"] == "upper"
    assert len(out["labels"]) == n_verts
    assert set(out["labels"]) <= {0} | set(range(11, 29))  # upper jaw FDI
    assert out["landmarks"] and {"class", "coord", "score", "fdi_tooth"} <= out["landmarks"][0].keys()
    assert {lm["class"] for lm in out["landmarks"]} <= {"Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint", "Cusp"}
    assert "Not for clinical diagnosis" in out["disclaimer"]


def test_predict_stl_style_duplicates(client):
    """OBJ converted from STL: every face has its own 3 vertices. One label per 'v' line, twins agree."""
    import trimesh
    m = trimesh.load_mesh(SCAN, process=False)
    V = m.vertices[m.faces.reshape(-1)]
    obj = "\n".join([f"v {x} {y} {z}" for x, y, z in V] +
                    [f"f {3*i+1}/{3*i+1} {3*i+2}/{3*i+2} {3*i+3}/{3*i+3}" for i in range(len(m.faces))])
    r = client.post("/predict", files={"file": ("scan.obj", obj.encode())}, data={"jaw": "upper"})
    assert r.status_code == 200, r.text
    labels = r.json()["labels"]
    assert len(labels) == len(V)
    orig_of = m.faces.reshape(-1)  # which original vertex each duplicate came from
    first = {}
    for o, lab in zip(orig_of, labels):
        assert first.setdefault(o, lab) == lab


def test_crop_larger_than_scan(client):
    """Scans with fewer vertices than crop_k must not crash the KDTree query."""
    import predict as P
    old, P._pipeline.crop_k = P._pipeline.crop_k, 10**7
    try:
        r = client.post("/predict", files={"file": ("scan.obj", SCAN.read_bytes())}, data={"jaw": "upper"})
    finally:
        P._pipeline.crop_k = old
    assert r.status_code == 200, r.text
