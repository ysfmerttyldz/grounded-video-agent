"""The control for short videos: the scan of the agent and as many further images as its check, spread evenly."""

import numpy as np
import pytest
from test_zoom_loop import SAMPLE, FakeVideo, FakeVLM

from src.agent.adaptive import run_adaptive
from src.agent.scan import clip_grid
from src.config import load_config
from src.even_short import Stored, even_short, extra_places
from src.long_search import even_looks, long_search
from src.parsing import choose_strategy


@pytest.mark.parametrize("duration", [4, 7, 12, 20, 33, 36, 50, 95, 120, 240, 300])
def test_same_number_of_images_as_the_agent(duration):
    cfg, video, vlm = load_config(), FakeVideo(duration), FakeVLM()
    trace = run_adaptive(SAMPLE, video, vlm, cfg).trace
    agent = long_search(SAMPLE, video, vlm, cfg, trace)
    before = len(vlm.looks)
    even = even_short(SAMPLE, video, vlm, cfg, trace, agent)
    new = vlm.looks[before:]
    assert abs(sum(map(len, new)) - 8 * len(agent["checked"])) <= 1       # only the further looks, rounded to whole looks of 3
    parts = sum(p["step"] == "scan" for p in agent["trace"])
    assert len(even["trace"]) == parts + len(new) and len(new) <= 16
    start, end = even["pred_segment"]
    assert 0 <= start < end <= duration


def test_the_looks_are_spread_over_the_whole_video():
    for duration in (12, 40, 120, 300):
        centres, length = clip_grid(duration, 2, 48)
        extra = np.array(extra_places(centres, length))
        gaps = np.diff(extra)
        assert (gaps > 0).all() and gaps.max() - gaps.min() <= length + 1e-6
        assert extra[0] <= centres[1] and extra[-1] >= centres[-2]


def test_a_stored_run_with_all_borders_gives_the_same_result():
    cfg, video, vlm = load_config(), FakeVideo(300), FakeVLM()
    trace = run_adaptive(SAMPLE, video, vlm, cfg).trace
    direct = even_short(SAMPLE, video, vlm, cfg, trace, None)
    relation = choose_strategy(SAMPLE.question, cfg["scan"]["why"], cfg["scan"]["use_during"], cfg["scan"]["overview"])[0]
    stored = Stored(even_looks(SAMPLE, video, vlm, cfg, trace), relation, cfg).subset(SAMPLE, 300)
    assert stored["prediction"] == direct["prediction"] and stored["pred_segment"] == direct["pred_segment"]
    assert np.allclose(stored["belief"], direct["belief"])


def test_overview_questions_keep_their_answer():
    record = [{"step": "glance", "times": [1.0], "raw": "[0.5, 0.5]"}]
    assert even_short(SAMPLE, FakeVideo(100), FakeVLM(), load_config(), record, None) is None
