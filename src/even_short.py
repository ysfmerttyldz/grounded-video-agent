"""Even looks for videos below six minutes, where the search agent has nothing to search. Same number of images, no choice.

There the agent spends its images on the scan and on the check: the 6 best places with 8 frames each, 48 images. This control
has the same scan and spends the same 48 images on 16 further looks of 3 frames, spread evenly over the video. In videos with
enough parts each look is centred on the border of two parts, as in `even_looks` for the longer videos.
The rule was fixed on 29 December 2026, before any of these looks was asked.
"""

from __future__ import annotations

import numpy as np

from src.agent.scan import window
from src.data.samples import Sample
from src.long_search import CHECK_FRAMES, CHECKED, Looker


def extra_places(centres: np.ndarray, length: float, frames: int = 3) -> list[float]:
    """Centres of the further looks: as many as the check of the agent pays for."""
    n = len(centres)
    wanted = round(min(CHECKED, n) * CHECK_FRAMES / frames)
    if n < 3:  # a video of a few seconds
        return [float(length * n * (k + 0.5) / wanted) for k in range(wanted)]
    borders = (centres[:-1] + centres[1:]) / 2
    if len(borders) >= wanted:
        return [float(borders[i]) for i in np.linspace(0, len(borders) - 1, wanted).round().astype(int)]
    return [float(c) for c in np.linspace(borders[0], borders[-1], wanted)]


def finish(eye: Looker, sample: Sample, places: list[dict], duration: float) -> dict:
    """Answer and moment with the formulas of the agent."""
    places = sorted(places, key=lambda p: p["time"])
    evidence, belief = eye.combine(places)
    answer = int(belief.argmax())
    return {"qid": sample.qid, "prediction": answer, "belief": belief.tolist(), "trace": places,
            "pred_segment": window(places[int(evidence[answer].argmax())]["time"], eye.c["window_seconds"], duration)}


def even_short(sample: Sample, video, vlm, cfg: dict, trace: list[dict], record: dict | None) -> dict | None:
    """`trace` is the record of the adaptive agent and `record` the one of the search agent, whose scan is not paid for twice."""
    eye = Looker(sample, video, vlm, cfg, trace)
    if not eye.searched:  # "where" and "how many": both methods keep the overview
        return None
    for p in (record or {}).get("trace", []):
        if p["step"] == "scan":
            first = p.get("first", p)
            eye.cache[eye.key(p["time"], p["length"], eye.c["clip_frames"])] = first["event"], first["options"]
    places = []
    for centre in [*map(float, eye.centres), *extra_places(eye.centres, eye.length, eye.c["clip_frames"])]:
        event, options = eye.look(centre, eye.length)
        places.append({"time": centre, "event": event, "options": options})
    return finish(eye, sample, places, video.duration)


class Stored:
    """A finished run of `even_looks` with all 47 borders holds these looks already, so no model is needed."""

    def __init__(self, even: dict, relation: str | None, cfg: dict):
        self.even, self.relation, self.c = even, relation, cfg["scan"]

    def subset(self, sample: Sample, duration: float) -> dict:
        from src.agent.scan import EPS, evidence_curves, softmax
        c, trace = self.c, sorted(self.even["trace"], key=lambda p: p["time"])
        relation = self.relation if trace[0]["event"] is not None else None

        def strength(places: list[dict]) -> tuple[np.ndarray, np.ndarray]:
            events = np.array([p["event"] for p in places]) if relation else None
            e = evidence_curves(np.array([p["options"] for p in places]).T, events, np.array([p["time"] for p in places]), relation,
                                c["horizon"], c.get("overlap", 0.0))
            return e, c["evidence_weight"] * np.log(e.max(1) + EPS)

        glance = np.log(np.array(self.even["belief"]) + 1e-300) - strength(trace)[1]  # the global view, up to a constant
        parts = trace[::2]  # parts and borders take turns
        centres = np.array([p["time"] for p in parts])
        extra = extra_places(centres, duration / len(parts), c["clip_frames"])
        places = parts + [min(trace[1::2], key=lambda p: abs(p["time"] - t)) for t in extra]
        evidence, weight = strength(places)
        belief = softmax(glance + weight)
        answer = int(belief.argmax())
        return {"prediction": answer, "belief": belief.tolist(), "trace": places,
                "pred_segment": window(places[int(evidence[answer].argmax())]["time"], c["window_seconds"], duration)}
