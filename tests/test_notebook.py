"""The simple agent of the notebook has to behave exactly like src/long_search.py, which produced the stored results."""

import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent.adaptive import run_adaptive
from src.config import load_config
from src.data.samples import Sample
from src.even_short import even_short
from src.long_search import even_looks, long_search

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "AID401_project.ipynb"


class FakeVideo:
    """A frame is only its time, so the fake model can tell places apart."""

    def __init__(self, duration):
        self.duration = duration

    def frame(self, t):
        return SimpleNamespace(t=t)


class FakeModel:
    """Repeatable scores that change smoothly with the time of the frames. Remembers every place that it saw."""

    def __init__(self):
        self.looks = []

    @staticmethod
    def score(times, text):
        a, b = zlib.crc32(text.encode()) % 97, zlib.crc32(text[::-1].encode()) % 89
        return float(np.mean([(0.5 + 0.5 * np.sin(t / (3 + a / 10) + b)) * (0.5 + 0.5 * np.sin(t / (70 + b) + a)) for t in times]))

    def choose(self, content, labels):
        times = [c.t for c in content if not isinstance(c, str)]
        p = np.array([0.1 + self.score(times, label) for label in labels])
        return (p / p.sum()).tolist()

    def choose_many(self, images, questions, labels):
        times = [i.t for i in images]
        self.looks.append((len(times), *times))
        return [[p, 1 - p] for p in (self.score(times, q) for q in questions)]


@pytest.fixture(scope="module")
def notebook():
    """The functions of the notebook, without running its other cells."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    wanted = ("def five_seconds", "def frames_with_times", "def look_at_video", "def compute_evidence", "def compute_belief",
              "def choose_next_place", "def search_agent", "def even_looks")
    from src.data.samples import LETTERS
    from src.parsing import choose_strategy, parse_answer, parse_json, parse_segment
    from src.video.frames import uniform_times
    space = {"np": np, "LETTERS": LETTERS, "choose_strategy": choose_strategy, "uniform_times": uniform_times, "parse_json": parse_json,
             "parse_answer": parse_answer, "parse_segment": parse_segment, "pd": __import__("pandas"),
             "read_question": lambda q: choose_strategy(q, overview=True)}
    for cell in cells:
        text = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(w in text for w in wanted):
            exec(text, space)
    return space


@pytest.mark.parametrize("duration", [30.0, 200.0, 900.0, 1800.0])
@pytest.mark.parametrize("question", ["what is in the drawer", "what did he do after sitting down", "what did she do before the man left",
                                      "why did the girl lean back at the start", "what is the man doing at the end"])
def test_same_places_and_same_result(notebook, duration, question):
    sample = Sample("1", "v", Path("v.mp4"), question, ["a", "b", "c", "d"], 0, "x", [[1.0, 5.0]])
    cfg, video = load_config(), FakeVideo(duration)
    first, second, ours = FakeModel(), FakeModel(), FakeModel()
    trace = run_adaptive(sample, video, first, cfg).trace
    expected = long_search(sample, video, second, cfg, trace)
    result = notebook["search_agent"](sample, video, ours)
    assert result["prediction"] == expected["prediction"]
    assert np.allclose(result["pred_segment"], expected["pred_segment"], atol=0.05)
    assert np.allclose(result["belief"], expected["belief"], atol=1e-3)
    known = sorted(set(first.looks) | set(second.looks))  # the stored agent keeps its first looks, so together they are all places
    for look in ours.looks:
        assert any(len(look) == len(other) and np.allclose(look, other, atol=0.05) for other in known)
    assert len({p for p in ours.looks}) == len(ours.looks)  # no place is paid for twice


@pytest.mark.parametrize("duration", [3.0, 30.0, 200.0, 300.0, 900.0, 1800.0])
@pytest.mark.parametrize("question", ["what is in the drawer", "what did he do after sitting down", "why did the girl lean back at the start"])
def test_even_looks_are_the_stored_ones(notebook, duration, question):
    sample = Sample("1", "v", Path("v.mp4"), question, ["a", "b", "c", "d"], 0, "x", [[1.0, 5.0]])
    cfg, video = load_config(), FakeVideo(duration)
    trace = run_adaptive(sample, video, FakeModel(), cfg).trace
    if duration > 360:  # long enough for a search
        expected = even_looks(sample, video, FakeModel(), cfg, trace)
    else:
        expected = even_short(sample, video, FakeModel(), cfg, trace, None)
    result = notebook["even_looks"](sample, video, FakeModel())
    assert result["prediction"] == expected["prediction"]
    assert np.allclose(result["pred_segment"], expected["pred_segment"], atol=0.05)
    assert np.allclose(result["belief"], expected["belief"], atol=1e-3)
    assert np.allclose([p["time"] for p in result["places"]], [p["time"] for p in expected["trace"]], atol=0.05)
