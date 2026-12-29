"""Even looks with a check: the search agent for long videos with its search taken out and nothing else changed.

  agent     scan of 48 parts, 32 looks chosen by the search,           check of the 6 best places with 8 frames each
  control   scan of 48 parts, 32 looks spread evenly over the video,   check of the 6 best places with 8 frames each

Both use the same 320 images, so their difference is the value of choosing the looks. The even looks lie on 32 of the 47
borders between the parts. Their scores are stored in a finished run of `even_looks`, so only the check is asked.
The rule was fixed on 29 December 2026, before any of these checks was asked.
"""

from __future__ import annotations

import numpy as np

from src.agent.scan import EPS, SHOWS, SUPPORTS, evidence_curves, softmax, window
from src.data.samples import Sample
from src.long_search import CHECK_FRAMES, CHECKED, SEARCH
from src.parsing import choose_strategy


def even_check(sample: Sample, video, vlm, cfg: dict, even: dict | None) -> dict | None:
    """`even` is the record of `even_looks` for this question. None if the agent did not search either."""
    if even is None:
        return None
    c, stored = cfg["scan"], sorted(even["trace"], key=lambda p: p["time"])
    relation, event_text, where = choose_strategy(sample.question, c["why"], c["use_during"], c["overview"]) if c["use_event"] else (None,) * 3
    if stored[0]["event"] is None:
        relation = None

    def combine(places: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        events = np.array([p["event"] for p in places]) if relation else None
        evidence = evidence_curves(np.array([p["options"] for p in places]).T, events, np.array([p["time"] for p in places]),
                                   relation, c["horizon"], c.get("overlap", 0.0))
        return evidence, c["evidence_weight"] * np.log(evidence.max(1) + EPS)

    glance = np.log(np.array(even["belief"]) + 1e-300) - combine(stored)[1]  # the global view, up to a constant
    parts, borders = stored[::2], stored[1::2]  # they take turns
    chosen = np.linspace(0, len(borders) - 1, min(SEARCH, len(borders))).round().astype(int)
    places = sorted([dict(p) for p in parts + [borders[i] for i in chosen]], key=lambda p: p["time"])

    # The check of the agent: the best places again with more frames, old and new score count the same.
    evidence, strength = combine(places)
    support = softmax(glance + strength) @ evidence
    best = sorted(range(len(places)), key=lambda j: -support[j])[:CHECKED]
    wording = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
    questions = ([SHOWS.format(what=event_text)] if relation else []) + [wording.format(what=o, question=sample.question) for o in sample.options]
    length = video.duration / len(parts)
    for j in best:
        p = places[j]
        times = [round(p["time"] + k * length / CHECK_FRAMES, 2) for k in np.arange(CHECK_FRAMES) - (CHECK_FRAMES - 1) / 2]
        scores = [float(x[0]) for x in vlm.choose_many([video.frame(t) for t in times], questions, ["Yes", "No"])]
        event, options = (scores[0], scores[1:]) if relation else (None, scores)
        if where is not None:  # "at the start", "in the middle", "at the end"
            prior = float(np.exp(-c["position_weight"] * abs(p["time"] / video.duration - where)))
            event, options = (event * prior, options) if relation else (event, [o * prior for o in options])
        p["first"] = {"event": p["event"], "options": p["options"]}
        p["options"] = [float(np.sqrt(a * b)) for a, b in zip(p["options"], options)]
        if event is not None:
            p["event"] = float(np.sqrt(p["event"] * event))

    evidence, strength = combine(places)
    belief = softmax(glance + strength)
    answer = int(belief.argmax())
    j = max(best, key=lambda k: evidence[answer][k])
    return {"qid": sample.qid, "prediction": answer, "pred_segment": window(places[j]["time"], c["window_seconds"], video.duration),
            "belief": belief.tolist(), "checked": [int(k) for k in best], "trace": places}
