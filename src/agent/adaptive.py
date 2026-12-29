"""Adaptive agent: the scan agent with a budget. It chooses every next clip from what it has seen so far.

  glance   32 frames of the whole video, as in the scan agent
  start    a few clips spread evenly over the video
  loop     update the belief, then look at the most promising clip that was not seen yet:
             refine    beside strong evidence for a likely answer
             follow    on the side of the event where the question expects the evidence
             explore   far from everything seen so far
  stop     the image budget is used up, or every clip was seen
  answer   the most believed option and its best clip, where the neighbours of a clip count too

The same search runs live (run_adaptive) and on the stored clip scores of a scan run (src/eval/adaptive.py). It only
receives the scores of clips it asked for. The idea and its first version were written with OpenAI Codex.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.agent.scan import (ANSWER, EPS, SHOWS, SUPPORTS, clip_grid, evidence_curves, run_scan, softmax, window)
from src.data.samples import LETTERS, Sample
from src.parsing import choose_strategy
from src.prediction import Prediction, with_timestamps
from src.video.frames import Video, uniform_times

Scores = tuple[float | None, list[float]]  # of one clip: the event (None without one) and every option


def search(glance: np.ndarray, centres: np.ndarray, relation: str | None, observe: Callable[[int], Scores], c: dict,
           budget: int | None, clips: int | None, smooth: float, glance_frames: int, choose: str = "adaptive",
           rng: np.random.Generator | None = None) -> tuple[int, int, list[int]]:
    """Answer, clip of the evidence, and the clips that were looked at, in order.

    budget, clips   images in total and clips to start with; None = no limit / all clips evenly spread
    choose          adaptive, or one of two controls with the same start and budget:
                    random = any unseen clip; shuffled = the adaptive rule, but it is told the scores of other clips.
                    The answer and the evidence always come from the true scores.
    """
    n = len(centres)
    cap = n if budget is None else min(n, (budget - glance_frames) // c["clip_frames"])
    start = cap if clips is None else min(cap, clips)
    order = [int((i + 0.5) * n / start) for i in range(start)]
    seen = {i: observe(i) for i in order}

    def combine(ids: np.ndarray, scores: list[Scores]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        events = np.array([s[0] for s in scores]) if relation else None
        evidence = evidence_curves(np.array([s[1] for s in scores]).T, events, centres[ids], relation,
                                   c["horizon"], c.get("overlap", 0.0))
        belief = softmax(np.log(glance + EPS) + c["evidence_weight"] * np.log(evidence.max(1) + EPS))
        return evidence, events, belief

    while len(seen) < cap:
        ids = np.array(sorted(seen))
        distance = np.abs(np.arange(n)[:, None] - ids).min(axis=1)
        if choose == "random":
            priority = rng.random(n)
        else:
            scores = [seen[i] for i in ids]
            if choose == "shuffled":
                scores = [scores[i] for i in rng.permutation(len(ids))]
            evidence, events, belief = combine(ids, scores)
            support, priority = belief @ evidence, np.zeros(n)
            for j, i in enumerate(ids):
                targets = [(i - 1, support[j]), (i + 1, support[j])]
                if relation in ("after", "before"):
                    targets.append((i + (1 if relation == "after" else -1), events[j]))
                for k, value in targets:
                    if 0 <= k < n:
                        priority[k] = max(priority[k], value)
            priority += 0.15 * distance / distance.max()
        priority[ids] = -np.inf
        order.append(int(priority.argmax()))
        seen[order[-1]] = observe(order[-1])

    ids = np.array(sorted(seen))
    evidence, _, belief = combine(ids, [seen[i] for i in ids])
    answer = int(belief.argmax())
    curve = np.zeros(n + 2)
    curve[ids + 1] = evidence[answer]
    score = curve[1:-1] + smooth * (curve[:-2] + curve[2:])
    return answer, int(ids[score[ids].argmax()]), order


def run_adaptive(sample: Sample, video: Video, vlm, cfg: dict, retriever=None) -> Prediction:
    c, a = cfg["scan"], cfg["adaptive"]
    relation, event_text, where = (choose_strategy(sample.question, c["why"], c["use_during"], c["overview"])
                                   if c["use_event"] else (None, None, None))
    if relation == "overview":  # nothing to search: the same as in the scan agent
        return run_scan(sample, video, vlm, cfg)
    seen: dict[float, object] = {}

    def look(times: list[float]) -> dict:
        for t in times:
            if t not in seen:
                seen[t] = video.frame(t)
        return {t: seen[t] for t in times}

    times = uniform_times(0, video.duration, c["glance_frames"])
    prompt = ANSWER.format(duration=video.duration, question=sample.prompt())
    glance = [float(p) for p in vlm.choose(with_timestamps(look(times)) + [prompt], list(LETTERS[:len(sample.options)]))]
    trace = [{"step": "glance", "times": times, "raw": str(glance), "relation": relation, "event_text": event_text}]

    centres, length = clip_grid(video.duration, c["clip_seconds"], c["max_clips"])
    wording = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
    questions = ([SHOWS.format(what=event_text)] if relation else []) + [
        wording.format(what=o, question=sample.question) for o in sample.options]

    def observe(i: int) -> Scores:
        clip = [round(float(centres[i] + k * length / c["clip_frames"]), 2)
                for k in np.arange(c["clip_frames"]) - (c["clip_frames"] - 1) / 2]
        scores = [float(p[0]) for p in vlm.choose_many(list(look(clip).values()), questions, ["Yes", "No"])]
        event, options = (scores[0], scores[1:]) if relation else (None, scores)
        if where is not None:  # "at the start / in the middle / at the end" of the video
            prior = float(np.exp(-c["position_weight"] * abs(centres[i] / video.duration - where)))
            event, options = (event * prior, options) if relation else (event, [o * prior for o in options])
        trace.append({"step": "clip", "index": i, "time": float(centres[i]), "event": event, "options": options})
        return event, options

    answer, clip, order = search(np.array(glance), centres, relation, observe, c, glance_frames=len(times), **a)
    return Prediction(answer, window(float(centres[clip]), c["window_seconds"], video.duration), len(seen),
                      "all clips" if len(order) == len(centres) else "budget", trace)
