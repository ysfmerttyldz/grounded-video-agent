"""The API model without a network: probabilities of the labels and the limit of the cost."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_api  # noqa: E402


def entry(token, p):
    return {"token": token, "logprob": math.log(p)}


def test_label_probabilities():
    probs, mass = run_api.label_probabilities([entry("Yes", 0.6), entry("No", 0.2), entry("yes", 0.1)], ["Yes", "No"])
    assert np.allclose(probs, [0.75, 0.25]) and np.isclose(mass, 0.8)
    probs, mass = run_api.label_probabilities([entry("Yes", 0.9), entry("The", 0.1)], ["Yes", "No"])
    assert np.allclose(probs, [0.9, 0.1]) and np.isclose(mass, 0.9)  # "No" is missing: at most as likely as the last token


def test_no_request_after_the_cost_limit(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    vlm = run_api.ApiVLM(8, max_cost=0.0)
    monkeypatch.setattr(vlm.session, "post", lambda *a, **k: pytest.fail("sent a request"))
    with pytest.raises(run_api.CostLimit):
        vlm.generate(["Hello"])


def test_requests_are_spread_over_time(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    vlm = run_api.ApiVLM(8, 1.0, "qwen4max")
    waits = []
    monkeypatch.setattr(run_api.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(run_api.time, "sleep", waits.append)
    for _ in range(3):
        vlm._wait()
    assert np.allclose(waits, [0, 60 / vlm.per_minute, 120 / vlm.per_minute])
