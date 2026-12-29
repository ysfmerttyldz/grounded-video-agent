"""The loop leaves a part that disappoints from near and finds the evidence somewhere else."""

import numpy as np

from src.agent.adaptive import run_adaptive
from src.config import load_config
from src.data.samples import Sample
from src.zoom_loop import LOOKS, START, agent_with, zoom_loop

SAMPLE = Sample("q", "v", None, "what does the man hold", ["a cup", "a ball", "a hat", "a dog"], 2, "long", [[1005, 1025]])


class FakeVideo:
    def __init__(self, duration):
        self.duration = duration

    def frame(self, t):
        return t  # the "image" is its time


class FakeVLM:
    """Around 300 s a part looks best from far, but its halves show nothing. The evidence is at 1015 s."""

    def __init__(self, trap=True):
        self.looks, self.trap = [], trap

    def choose(self, content, labels):
        return [0.25] * len(labels)

    def choose_many(self, images, questions, labels):
        self.looks.append(images)
        step, middle = images[1] - images[0], images[1]
        true = 0.8 * float(np.exp(-min(abs(t - 1015) for t in images) / 20))
        trap = 0.9 if self.trap and step > 10 and abs(middle - 281.25) < 1 else 0.0
        yes = [0.05, 0.05, max(0.05, true, trap), 0.05]
        return [[p, 1 - p] for p in yes[:len(questions)]]


def test_it_leaves_a_part_that_disappoints():
    cfg, video, vlm = load_config(), FakeVideo(1800), FakeVLM()
    result = zoom_loop(SAMPLE, video, vlm, cfg, run_adaptive(SAMPLE, video, vlm, cfg).trace)
    steps = result["trace"]
    assert len(steps) == LOOKS and [s["step"] for s in steps[:START]] == ["start"] * START
    zooms = [s for s in steps if s["step"] == "zoom"]
    assert abs(zooms[0]["time"] - 281.25) < 20           # the trap is opened first
    assert any(abs(s["time"] - 1015) < 20 for s in zooms)  # then the search goes to the true place
    start, end = result["pred_segment"]
    assert result["prediction"] == 2 and end - start == 5 and start < 1025 and end > 1005


def test_places_that_were_cut_are_replaced_by_their_halves():
    cfg, video, vlm = load_config(), FakeVideo(1800), FakeVLM(trap=False)
    steps = zoom_loop(SAMPLE, video, vlm, cfg, run_adaptive(SAMPLE, video, vlm, cfg).trace)["trace"]
    assert sum(s["step"] == "zoom" for s in steps) == 2 * sum(s["cut"] for s in steps)
    assert min(s["length"] for s in steps) >= 1800 / 48 / 4


def test_nothing_to_zoom_in_a_shorter_video():
    cfg, video, vlm = load_config(), FakeVideo(300), FakeVLM()
    assert zoom_loop(SAMPLE, video, vlm, cfg, run_adaptive(SAMPLE, video, vlm, cfg).trace) is None


def test_more_looks_go_on_from_the_same_start():
    cfg, video, vlm = load_config(), FakeVideo(1800), FakeVLM()
    agent, cache = run_adaptive(SAMPLE, video, vlm, cfg), {}
    short = zoom_loop(SAMPLE, video, vlm, cfg, agent.trace, cache=cache)["trace"]
    long = zoom_loop(SAMPLE, video, vlm, cfg, agent.trace, 42, cache)["trace"]
    assert len(long) == 42 and [s["time"] for s in long[:LOOKS - 1]] == [s["time"] for s in short[:LOOKS - 1]]
    same = agent_with(SAMPLE, video, vlm, cfg, agent.trace, LOOKS, cache)
    assert same["prediction"] == agent.answer and same["pred_segment"] == agent.segment
    before = len(vlm.looks)
    more = agent_with(SAMPLE, video, vlm, cfg, agent.trace, 42, cache)
    assert len(set(more["order"])) == 42 and len(vlm.looks) - before <= 21
