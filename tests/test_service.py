"""The whole picture-to-output flow, with an untrained model."""

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from agents.case_agent import LoopSettings, save_settings
from api.main import app
from models.efficientnet import build_model, cpu_state, save_model
from preprocessing.image_cleaning import standardize
from preprocessing.image_quality import measure
from reliability.policy import Policy, PolicyStore
from reliability.scoring import MODEL_FEATURES
from reliability.uncertainty import NoveltyDetector
from scripts.make_standin_data import draw


@pytest.fixture
def client(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setenv("FRR_PROFILE", "smoke")  # checks drift from 20 pictures on
    monkeypatch.setenv("FRR_OUTPUT_DIR", str(tmp_path))
    torch.manual_seed(0)
    for name in ("final_model.pt", "peer_model.pt"):
        save_model(tmp_path / name, cpu_state(build_model(False)), 64, 80, name="fedavg")
    rng = np.random.default_rng(0)
    (tmp_path / "reliability").mkdir()
    NoveltyDetector.fit(rng.normal(size=(100, 1280))).save(tmp_path / "reliability/novelty.npz")
    store = PolicyStore(tmp_path / "reliability/policies")
    rows = [measure(standardize(draw(1, rng, 120)[:, :, ::-1], 80)) for _ in range(60)]
    reference = pd.DataFrame(rows).assign(site=np.resize(["A", "B", "C"], 60))
    for name in MODEL_FEATURES:
        reference[name] = rng.normal(size=60)
    policy = Policy(1.0, 0.0, 9.0, 1e9, 0.15, True, 0.0)
    store.add(policy, reference)
    store.decide(1, True, "tester")
    save_settings(store, LoopSettings(1, 0.0, 0.5, 1.0, True))
    with TestClient(app) as test_client:
        yield test_client


def picture(seed: int, factor: float = 1.0) -> bytes:
    image = draw(1, np.random.default_rng(seed), 120) * factor
    return cv2.imencode(".png", image.astype(np.uint8))[1].tobytes()


def send(client, data: bytes, site: str = "A"):
    return client.post("/examine", files={"file": ("p.png", data)}, data={"site": site})


def test_picture_in_output_out(client):
    result = send(client, picture(1)).json()
    assert result["decision"] == "AI_PREDICTION" and sum(result["probabilities"]) > 0.99
    assert [s["agent"] for s in result["steps"]] == [
        "Quality agent", "Grader", "Reliability agent", "Audit agent",
    ]
    assert result["images"]["heatmap"] and not result["images"]["enhanced"]
    assert client.get("/events").json()[0]["steps"]


def test_drift_feeds_back_into_the_next_decision(client):
    for number in range(20):
        last = send(client, picture(number, 0.45)).json()
    assert "critical" in last["steps"][-1]["detail"] and last["site_status"] == "hold"
    held = send(client, picture(99)).json()
    assert held["decision"] == "CLINICIAN_REVIEW"
    assert send(client, picture(99), "C").json()["decision"] == "AI_PREDICTION"
    assert len(client.get("/referrals").json()) == 1
    assert client.post("/sites/A/release-hold", json={"person": "tester"}).status_code == 200
    assert send(client, picture(99)).json()["decision"] == "AI_PREDICTION"


def test_bad_input_gives_clear_errors(client):
    assert send(client, b"not a picture").status_code == 422
    assert send(client, picture(1), "Z").status_code == 404
