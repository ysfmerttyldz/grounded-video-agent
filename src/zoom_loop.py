"""Trial: a zoom that can change its mind (second version of src/zoom.py, not part of the main method).

src/zoom.py picks two parts once and stays with them. Here every step chooses again:

  start    the first 10 looks of the adaptive agent, evenly spread
  loop     take the most promising place and do one of two things, until the 21 looks are used up
             zoom      a place that was seen already is cut in half, and both halves get a look (2 looks)
             explore   a part that was not seen yet gets a look (1 look)
           A place that was cut no longer counts, only its halves do. If they look worse than the whole did,
           another place is now the most promising one, and the search goes there.
  answer   the belief uses all looks, and the moment is the best place that was not cut any further

The scores of parts that the adaptive agent has seen are taken from its record, so only the other looks cost something.
`looks_allowed` sets a larger budget. A run with 42 looks starts with the same steps as one with 21, so `cache` keeps the scores.
`agent_with` is the adaptive agent itself with the same larger budget: the fair comparison for the loop.
"""

from __future__ import annotations

import json

import numpy as np

from src.agent.adaptive import search
from src.agent.scan import EPS, SHOWS, SUPPORTS, clip_grid, evidence_curves, softmax, window
from src.data.samples import Sample
from src.parsing import choose_strategy

START, LOOKS = 10, 21
EXPLORE = 0.15  # weight of the distance to the parts seen so far, as in the adaptive agent


def zoom_loop(sample: Sample, video, vlm, cfg: dict, trace: list[dict], looks_allowed: int = LOOKS, cache: dict | None = None) -> dict | None:
    """Answer and moment, or None if there is nothing to zoom into. trace: record of the adaptive agent."""
    c = cfg["scan"]
    first = next(s for s in trace if s["step"] == "glance")
    known = {s["index"]: s for s in trace if s["step"] == "clip"}
    centres, length = clip_grid(video.duration, c["clip_seconds"], c["max_clips"])
    smallest = 2 * c["window_seconds"]  # a place of at most this length is not cut any more
    if len(known) < LOOKS or length <= smallest:
        return None
    relation, event_text = first["relation"], first["event_text"]
    where = choose_strategy(sample.question, c["why"], c["use_during"], c["overview"])[2] if c["use_event"] else None
    glance = np.array(json.loads(first["raw"]))
    wording = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
    questions = ([SHOWS.format(what=event_text)] if relation else []) + [
        wording.format(what=o, question=sample.question) for o in sample.options]
    looks: list[dict] = []
    cache = {} if cache is None else cache

    def look(centre: float, size: float, part: int, action: str) -> None:
        if size == length and part in known:
            event, options = known[part]["event"], known[part]["options"]
        elif (round(centre, 3), round(size, 3)) in cache:
            event, options = cache[round(centre, 3), round(size, 3)]
        else:
            times = [round(centre + k * size / c["clip_frames"], 2) for k in np.arange(c["clip_frames"]) - (c["clip_frames"] - 1) / 2]
            scores = [float(p[0]) for p in vlm.choose_many([video.frame(t) for t in times], questions, ["Yes", "No"])]
            event, options = (scores[0], scores[1:]) if relation else (None, scores)
            if where is not None:
                prior = float(np.exp(-c["position_weight"] * abs(centre / video.duration - where)))
                event, options = (event * prior, options) if relation else (event, [o * prior for o in options])
            cache[round(centre, 3), round(size, 3)] = event, options
        looks.append({"step": action, "part": part, "time": centre, "length": size, "event": event, "options": options, "cut": False})

    def combine() -> tuple[np.ndarray, np.ndarray]:
        """Evidence per option and look, and the belief in every option: the formulas of the adaptive agent."""
        events = np.array([s["event"] for s in looks]) if relation else None
        evidence = evidence_curves(np.array([s["options"] for s in looks]).T, events, np.array([s["time"] for s in looks]),
                                   relation, c["horizon"], c.get("overlap", 0.0))
        return evidence, softmax(np.log(glance + EPS) + c["evidence_weight"] * np.log(evidence.max(1) + EPS))

    n = len(centres)
    for i in range(START):
        part = int((i + 0.5) * n / START)
        look(float(centres[part]), length, part, "start")
    while len(looks) < looks_allowed:
        evidence, belief = combine()
        support = belief @ evidence
        seen = sorted({s["part"] for s in looks})
        # Places that can be cut, with their own support.
        choices = [(support[j], 1, j) for j, s in enumerate(looks)
                   if not s["cut"] and s["length"] > smallest and len(looks) + 2 <= looks_allowed]
        # Parts that were not seen: half of the support of the part beside them, and a bonus for being far from everything seen.
        distance = np.abs(np.arange(n)[:, None] - np.array(seen)).min(axis=1)
        now = {i: max(support[j] for j, s in enumerate(looks) if s["part"] == i and not s["cut"]) for i in seen}
        for i in set(range(n)) - set(seen):
            choices.append((0.5 * max(now.get(i - 1, 0.0), now.get(i + 1, 0.0)) + EXPLORE * distance[i] / distance.max(), 0, i))
        if not choices:
            break
        _, zoom, target = max(choices)
        if zoom:
            place = looks[target]
            place["cut"] = True
            half = place["length"] / 2
            for side in (-0.5, 0.5):
                look(place["time"] + side * half, half, place["part"], "zoom")
        else:
            look(float(centres[target]), length, target, "explore")

    evidence, belief = combine()
    answer = int(belief.argmax())
    best = max((j for j, s in enumerate(looks) if not s["cut"]), key=lambda j: evidence[answer][j])
    return {"qid": sample.qid, "prediction": answer, "pred_segment": window(looks[best]["time"], c["window_seconds"], video.duration),
            "belief": belief.tolist(), "trace": looks}


def agent_with(sample: Sample, video, vlm, cfg: dict, trace: list[dict], looks_allowed: int, cache: dict) -> dict | None:
    """The adaptive agent, unchanged, with a larger number of looks. Its first 21 looks are the ones in its record."""
    c, a = cfg["scan"], cfg["adaptive"]
    first = next(s for s in trace if s["step"] == "glance")
    known = {s["index"]: s for s in trace if s["step"] == "clip"}
    if len(known) < LOOKS:
        return None
    centres, length = clip_grid(video.duration, c["clip_seconds"], c["max_clips"])
    relation, event_text = first["relation"], first["event_text"]
    where = choose_strategy(sample.question, c["why"], c["use_during"], c["overview"])[2] if c["use_event"] else None
    wording = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
    questions = ([SHOWS.format(what=event_text)] if relation else []) + [
        wording.format(what=o, question=sample.question) for o in sample.options]

    def observe(i: int) -> tuple:
        if i in known:
            return known[i]["event"], known[i]["options"]
        centre = float(centres[i])
        key = round(centre, 3), round(length, 3)
        if key not in cache:
            times = [round(centre + k * length / c["clip_frames"], 2) for k in np.arange(c["clip_frames"]) - (c["clip_frames"] - 1) / 2]
            scores = [float(p[0]) for p in vlm.choose_many([video.frame(t) for t in times], questions, ["Yes", "No"])]
            event, options = (scores[0], scores[1:]) if relation else (None, scores)
            if where is not None:
                prior = float(np.exp(-c["position_weight"] * abs(centre / video.duration - where)))
                event, options = (event * prior, options) if relation else (event, [o * prior for o in options])
            cache[key] = event, options
        return cache[key]

    glance = np.array(json.loads(first["raw"]))
    frames = len(first["times"])
    answer, clip, order = search(glance, centres, relation, observe, c, budget=frames + looks_allowed * c["clip_frames"],
                                 clips=a["clips"], smooth=a["smooth"], glance_frames=frames)
    return {"qid": sample.qid, "prediction": answer, "pred_segment": window(float(centres[clip]), c["window_seconds"], video.duration), "order": order}
