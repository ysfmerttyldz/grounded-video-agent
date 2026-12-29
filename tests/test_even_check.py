"""The control without the search: same images as the agent, and the formulas of the agent."""

import numpy as np
from test_zoom_loop import SAMPLE, FakeVideo, FakeVLM

from src import long_search as agent_file
from src.agent.adaptive import run_adaptive
from src.config import load_config
from src.even_check import even_check
from src.long_search import even_looks, long_search


def test_same_number_of_images_as_the_agent():
    for duration in (900, 1800):
        cfg, video, vlm = load_config(), FakeVideo(duration), FakeVLM()
        trace = run_adaptive(SAMPLE, video, vlm, cfg).trace
        agent, even = long_search(SAMPLE, video, vlm, cfg, trace), even_looks(SAMPLE, video, vlm, cfg, trace)
        before = len(vlm.looks)
        result = even_check(SAMPLE, video, vlm, cfg, even)
        assert [len(x) for x in vlm.looks[before:]] == [8] * 6          # only the check is asked
        assert len(result["trace"]) == 48 + 32 and len(agent["trace"]) - 48 == 32
        assert np.isclose(np.diff(result["pred_segment"])[0], cfg["scan"]["window_seconds"])


def test_the_check_is_the_one_of_the_agent(monkeypatch):
    """Without looks in between, control and agent must be the same method."""
    cfg, video, vlm = load_config(), FakeVideo(1800), FakeVLM()
    trace = run_adaptive(SAMPLE, video, vlm, cfg).trace
    even = even_looks(SAMPLE, video, vlm, cfg, trace)
    monkeypatch.setattr(agent_file, "SEARCH", 0)
    monkeypatch.setattr("src.even_check.SEARCH", 0)
    agent, result = long_search(SAMPLE, video, vlm, cfg, trace), even_check(SAMPLE, video, vlm, cfg, even)
    assert result["prediction"] == agent["prediction"] and result["pred_segment"] == agent["pred_segment"]
    assert np.allclose(result["belief"], agent["belief"]) and sorted(result["checked"]) == sorted(agent["checked"])


def test_overview_questions_keep_their_answer():
    assert even_check(SAMPLE, FakeVideo(1800), FakeVLM(), load_config(), None) is None
