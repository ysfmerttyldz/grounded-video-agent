"""The helpers behind the tables of the notebook, on small examples with known results."""

import numpy as np

from src.eval.analysis import adaptive_from_scores, average_values, bootstrap, over_budget, with_five_seconds


def record(qid, prediction, segment):
    return {"qid": qid, "qtype": "CW", "answer": 0, "prediction": prediction, "segments": [[10.0, 20.0]], "pred_segment": segment}


def test_five_seconds_keeps_the_middle_and_fills_missing_segments():
    run = with_five_seconds({"v_1": record("v_1", 0, [10.0, 20.0]), "v_2": record("v_2", 0, None)}, {"v_1": 40.0, "v_2": 40.0})
    assert run["v_1"]["pred_segment"] == [12.5, 17.5]
    assert run["v_2"]["pred_segment"] == [17.5, 22.5]


def test_bootstrap_draws_videos():
    mean, drawn = bootstrap({"a_1": 100.0, "a_2": 100.0, "b_1": 0.0}, {"a_1": 0.0, "a_2": 0.0, "b_1": 0.0})
    assert np.isclose(mean, 200 / 3)
    assert set(np.round(drawn, 1)) == {0.0, 66.7, 100.0}  # both questions of video a always come together


def test_average_values_and_budget():
    right, wrong = {"v_1": record("v_1", 0, [12.0, 17.0])}, {"v_1": record("v_1", 1, [12.0, 17.0])}
    assert average_values([right, wrong]) == {"v_1": 50.0}
    scores = {"short": [{"step": "scan", "times": [0.0] * 21}], "long": [{"step": "scan", "times": [0.0] * 22}], "none": [{"step": "glance"}]}
    assert over_budget(scores) == {"long"}


def test_questions_without_a_clip_search_keep_their_record():
    run = {"v_1": record("v_1", 0, [12.0, 17.0])}
    assert adaptive_from_scores(run, {"v_1": [{"step": "glance", "times": [1.0, 3.0], "raw": "[0.9, 0.1]"}]}, {}) == run
