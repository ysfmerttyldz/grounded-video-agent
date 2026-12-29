"""The search sees the whole video first, keeps all places in memory and comes back after a wrong favourite."""

import json
from pathlib import Path

import pytest
from test_zoom_loop import SAMPLE, FakeVideo, FakeVLM

from src.agent.adaptive import run_adaptive
from src.config import load_config
from src.data.samples import Sample
from src.long_search import CHECKED, SEARCH, even_looks, long_search
from src.zoom_loop import agent_with


def run(method, duration=1800, **kind):
    cfg, video, vlm, cache = load_config(), FakeVideo(duration), FakeVLM(**kind), {}
    trace = run_adaptive(SAMPLE, video, vlm, cfg).trace
    before = len(vlm.looks)
    return method(SAMPLE, video, vlm, cfg, trace, cache), vlm.looks[before:], (cfg, video, vlm, trace, cache)


def test_it_finds_the_evidence_after_a_wrong_favourite():
    result, looks, _ = run(long_search)
    memory = result["trace"]
    assert [p["part"] for p in memory[:48]] == list(range(48))            # nothing is left out
    opened = [p["part"] for p in memory[:48] if p["open"]]
    assert 7 in opened and 27 in opened                                   # the trap and the true part
    start, end = result["pred_segment"]
    assert result["prediction"] == 2 and end - start == 5 and start < 1025 and end > 1005


def test_the_budget_is_96_looks():
    for duration in (900, 1800):
        result, looks, _ = run(long_search, duration)
        assert sum(p["step"] == "search" for p in result["trace"]) <= SEARCH
        assert sum(len(x) for x in looks) + 21 * 3 <= 96 * 3 and sum(len(x) == 8 for x in looks) == CHECKED
        assert min(p["length"] for p in result["trace"]) > 4


def test_even_looks_have_the_same_budget():
    result, looks, _ = run(even_looks)
    assert len(result["trace"]) == 95 and len(looks) == 95 - 21


def test_scores_are_shared_with_the_agent_with_42_looks():
    _, _, (cfg, video, vlm, trace, cache) = run(long_search)
    before = len(vlm.looks)
    agent_with(SAMPLE, video, vlm, cfg, trace, 42, cache)
    assert len(vlm.looks) == before  # all of its parts were seen in the scan


def test_questions_without_a_search_keep_the_answer_of_the_agent():
    cfg, record = load_config(), [{"step": "glance", "times": [1.0], "raw": "[0.5, 0.5]"}]
    for method in (long_search, even_looks):
        assert method(SAMPLE, FakeVideo(1800), FakeVLM(), cfg, record) is None


def test_short_videos_are_scanned_and_checked():
    for duration, parts in ((20, 10), (40, 20), (120, 48)):
        result, looks, _ = run(long_search, duration)
        assert [p["step"] for p in result["trace"]] == ["scan"] * parts   # no part is long enough to be cut
        assert len(result["checked"]) == CHECKED and sum(len(x) == 8 for x in looks) == CHECKED
        assert len(looks) == max(0, parts - 21) + CHECKED                 # the looks of the agent are not repeated


@pytest.mark.parametrize("dataset, duration", [("deveqa", 150.0), ("lvbench30", 1800.0)])
def test_reproduce_gives_the_answers_of_the_methods(monkeypatch, tmp_path, dataset, duration):
    """scripts/reproduce.py on one question returns what the methods return, with evidence of five seconds."""
    from scripts import reproduce

    calls = []
    record = {"qid": "1", "prediction": 1, "pred_segment": [0.0, 60.0]}

    def run_method(method, samples, vlm, retriever, cfg, out_root):
        folder = out_root / reproduce.run_id(method, cfg)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "preds.jsonl").write_text(json.dumps(record), encoding="utf-8")
        (folder / "traces.jsonl").write_text(json.dumps({"qid": "1", "trace": []}), encoding="utf-8")

    class Clip:
        def __init__(self, *_):
            self.duration = duration

        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda *_: None  # noqa: E731

    def fake(name, result):
        return lambda *_: calls.append(name) or result

    monkeypatch.setattr(reproduce, "run_method", run_method)
    monkeypatch.setattr(reproduce, "Video", Clip)
    monkeypatch.setattr(reproduce, "long_search", fake("agent", {"prediction": 2, "pred_segment": [10.0, 15.0]}))
    monkeypatch.setattr(reproduce, "even_looks", fake("borders", None))
    monkeypatch.setattr(reproduce, "even_short", fake("short", {"prediction": 3, "pred_segment": [20.0, 25.0]}))
    cfg = load_config()
    cfg["data"]["dataset"] = dataset
    line = reproduce.answer(Sample("1", "v", Path("v.mp4"), "what is it", ["a", "b", "c", "d"], 2, "x", [[10.0, 15.0]]), None, cfg, tmp_path)
    assert calls == ["agent", "borders" if duration > 360 else "short"]
    assert line["agent"]["prediction"] == 2 and line["agent"]["pred_segment"] == [10.0, 15.0]
    assert line["single"]["pred_segment"] == [27.5, 32.5]
    assert line["even"]["prediction"] == (1 if duration > 360 else 3)  # no search: the overview answers
