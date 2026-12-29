"""Does the adaptive agent use what it sees? Its search and two controls on the stored clip scores of a scan run.

No GPU is needed: the search only receives the scores of the clips it asks for, so the result is what the model would
have given live. Running time is not measured here.
"""

from __future__ import annotations

import json
import zlib

import numpy as np

from src.agent.adaptive import search
from src.agent.scan import window

# Fixed on 26 December, before the first scan run on test. "adaptive" has the settings of `adaptive` in the config.
VARIANTS = {
    "adaptive": {"budget": 96, "clips": 10, "smooth": 0.25},
    "uniform clips": {"budget": 96, "clips": None, "smooth": 0.25},                      # evenly spread, no choice
    "random clips": {"budget": 96, "clips": 10, "smooth": 0.25, "choose": "random"},
    "shuffled scores": {"budget": 96, "clips": 10, "smooth": 0.25, "choose": "shuffled"},  # same rule, wrong feedback
    "all clips": {"budget": None, "clips": None, "smooth": 0.25},
    "all clips, no smoothing": {"budget": None, "clips": None, "smooth": 0.0},           # scan agent without its loop
}


def replay(qid: str, trace: list[dict], c: dict, variant: dict, seed: int = 0) -> dict | None:
    """Prediction of a variant from the stored trace of the scan agent; None if the question was not scanned."""
    glance, scan = trace[0], next((s for s in trace if s["step"] == "scan"), None)
    if scan is None:
        return None
    duration = glance["times"][0] + glance["times"][-1]  # the frames are the middles of equal parts
    centres, events, options = np.array(scan["times"]), scan["event"], scan["options"]
    answer, clip, order = search(np.array(json.loads(glance["raw"])), centres, scan["relation"],
                                 lambda i: (events[i] if events else None, [o[i] for o in options]), c,
                                 glance_frames=len(glance["times"]),
                                 rng=np.random.default_rng([seed, zlib.crc32(qid.encode())]), **variant)
    return {"prediction": answer, "pred_segment": window(float(centres[clip]), c["window_seconds"], duration),
            "images": len(glance["times"]) + c["clip_frames"] * len(order), "all_clips": len(order) == len(centres),
            "clip_times": [float(centres[i]) for i in order]}
