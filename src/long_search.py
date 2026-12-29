"""Trial: a search agent for long videos (not part of the main method). First the whole video from far, then a systematic search.

  scan     every one of the 48 parts of the video gets a look (3 frames), so no part of the video is left out
  memory   all places that were seen stay in a list with their scores, nothing is thrown away
  search   take the best place of the list and look at its pieces (4 pieces, or 2 if it is shorter than 20 s). The pieces
           replace the place in the list. If they disappoint, another place is now the best one and the search returns to it.
           The three best parts of the scan are opened first, so one wrong favourite cannot use up all looks.
  check    the six best places are looked at again with 8 frames each. Old and new score count the same.
  answer   the belief formula of the adaptive agent over all looks. The moment is the best of the six places for this answer.

In videos below 6 minutes no part is long enough to be cut, so the search has nothing to do: the agent then scans every part
(2 seconds or longer) and checks the six best ones.

Budget: 96 looks of 3 frames = 48 (scan) + 32 (search) + 16 (check: 6 x 8 = 48 frames), next to the 32 frames of the glance.
`even_looks` spends the same budget without any choice: the scan, and a look at each of the 47 borders between the parts.
The glance and the looks of the adaptive agent are taken from its record, so they are not paid for twice.
"""

from __future__ import annotations

import json

import numpy as np

from src.agent.scan import EPS, SHOWS, SUPPORTS, clip_grid, evidence_curves, softmax, window
from src.data.samples import Sample
from src.parsing import choose_strategy

SEARCH, FIRST = 32, 3        # looks of the search, and parts that are always opened
CHECKED, CHECK_FRAMES = 6, 8
SMALLEST = 5.0               # seconds: a place is only cut if its pieces are not much shorter than the returned moment


class Looker:
    """Asks the model about one short piece of the video and remembers every answer."""

    def __init__(self, sample: Sample, video, vlm, cfg: dict, trace: list[dict], cache: dict | None = None):
        c = self.c = cfg["scan"]
        self.video, self.vlm, self.cache = video, vlm, {} if cache is None else cache
        first = next(s for s in trace if s["step"] == "glance")
        known = [s for s in trace if s["step"] == "clip"]
        self.searched = bool(known)  # some questions are answered from the glance alone
        if not self.searched:  # their record has no event and no scores of clips
            return
        self.glance, self.relation = np.array(json.loads(first["raw"])), first["relation"]
        self.where = choose_strategy(sample.question, c["why"], c["use_during"], c["overview"])[2] if c["use_event"] else None
        wording = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
        self.questions = ([SHOWS.format(what=first["event_text"])] if self.relation else []) + [
            wording.format(what=o, question=sample.question) for o in sample.options]
        self.centres, self.length = clip_grid(video.duration, c["clip_seconds"], c["max_clips"])
        for s in known:
            self.cache[self.key(float(self.centres[s["index"]]), self.length, c["clip_frames"])] = s["event"], s["options"]

    def key(self, centre: float, length: float, frames: int) -> tuple:
        place = round(centre, 3), round(length, 3)
        return place if frames == self.c["clip_frames"] else (*place, frames)  # the short form is shared with src/zoom_loop.py

    def look(self, centre: float, length: float, frames: int | None = None) -> tuple:
        """Score of the event (None without one) and of every option for this piece."""
        c, frames = self.c, frames or self.c["clip_frames"]
        key = self.key(centre, length, frames)
        if key not in self.cache:
            times = [round(centre + k * length / frames, 2) for k in np.arange(frames) - (frames - 1) / 2]
            scores = [float(p[0]) for p in self.vlm.choose_many([self.video.frame(t) for t in times], self.questions, ["Yes", "No"])]
            event, options = (scores[0], scores[1:]) if self.relation else (None, scores)
            if self.where is not None:  # "at the start", "in the middle", "at the end"
                prior = float(np.exp(-c["position_weight"] * abs(centre / self.video.duration - self.where)))
                event, options = (event * prior, options) if self.relation else (event, [o * prior for o in options])
            self.cache[key] = event, options
        return self.cache[key]

    def combine(self, places: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Evidence per option and place, and the belief in every option: the formulas of the adaptive agent."""
        events = np.array([p["event"] for p in places]) if self.relation else None
        evidence = evidence_curves(np.array([p["options"] for p in places]).T, events, np.array([p["time"] for p in places]),
                                   self.relation, self.c["horizon"], self.c.get("overlap", 0.0))
        return evidence, softmax(np.log(self.glance + EPS) + self.c["evidence_weight"] * np.log(evidence.max(1) + EPS))


def long_search(sample: Sample, video, vlm, cfg: dict, trace: list[dict], cache: dict | None = None) -> dict | None:
    """Answer and moment, or None if the adaptive agent did not search either."""
    eye = Looker(sample, video, vlm, cfg, trace, cache)
    if not eye.searched:
        return None
    memory: list[dict] = []

    def add(centre: float, length: float, part: int, step: str) -> None:
        event, options = eye.look(centre, length)
        memory.append({"step": step, "part": part, "time": centre, "length": length, "event": event, "options": options, "open": False})

    # 1. Scan: every part once.
    for i, centre in enumerate(eye.centres):
        add(float(centre), eye.length, i, "scan")
    evidence, belief = eye.combine(memory)
    favourites = list(np.argsort(-(belief @ evidence), kind="stable")[:FIRST])

    # 2. Search: open the best place of the memory, again and again.
    used, last, order = 0, None, []
    while True:
        evidence, belief = eye.combine(memory)
        support = belief @ evidence
        can = [j for j, p in enumerate(memory) if not p["open"] and p["length"] > 1.5 * SMALLEST
               and used + (4 if p["length"] >= 20 else 2) <= SEARCH]
        if not can:
            break
        j = int(favourites.pop(0)) if favourites and int(favourites[0]) in can else max(can, key=lambda k: support[k])
        place = memory[j]
        order.append("start" if last is None else "deeper" if place["part"] == last else "return" if any(
            p["open"] and p["part"] == place["part"] for p in memory) else "next")
        place["open"], last = True, place["part"]
        pieces = 4 if place["length"] >= 20 else 2
        size = place["length"] / pieces
        for k in range(pieces):
            add(place["time"] + (k - (pieces - 1) / 2) * size, size, place["part"], "search")
        used += pieces

    # 3. Check: the best places again, with more frames.
    evidence, belief = eye.combine(memory)
    support = belief @ evidence
    best = sorted((j for j, p in enumerate(memory) if not p["open"]), key=lambda j: -support[j])[:CHECKED]
    before = int(belief.argmax())
    for j in best:
        event, options = eye.look(memory[j]["time"], memory[j]["length"], CHECK_FRAMES)
        memory[j]["first"] = {"event": memory[j]["event"], "options": memory[j]["options"]}
        memory[j]["options"] = [float(np.sqrt(a * b)) for a, b in zip(memory[j]["options"], options)]
        if event is not None:
            memory[j]["event"] = float(np.sqrt(memory[j]["event"] * event))

    # 4. Answer and moment.
    evidence, belief = eye.combine(memory)
    answer = int(belief.argmax())
    j = max(best, key=lambda k: evidence[answer][k])
    return {"qid": sample.qid, "prediction": answer, "pred_segment": window(memory[j]["time"], eye.c["window_seconds"], video.duration),
            "belief": belief.tolist(), "before_check": before, "order": order, "checked": best, "trace": memory}


def even_looks(sample: Sample, video, vlm, cfg: dict, trace: list[dict], cache: dict | None = None) -> dict | None:
    """The same budget without any choice. Score and moment as in the adaptive agent, without its neighbour bonus."""
    eye = Looker(sample, video, vlm, cfg, trace, cache)
    if not eye.searched:
        return None
    centres = sorted([*map(float, eye.centres), *(float(x) for x in (eye.centres[:-1] + eye.centres[1:]) / 2)])
    places = []
    for centre in centres:
        event, options = eye.look(centre, eye.length)
        places.append({"time": centre, "event": event, "options": options})
    evidence, belief = eye.combine(places)
    answer = int(belief.argmax())
    return {"qid": sample.qid, "prediction": answer, "belief": belief.tolist(), "trace": places,
            "pred_segment": window(centres[int(evidence[answer].argmax())], eye.c["window_seconds"], video.duration)}
