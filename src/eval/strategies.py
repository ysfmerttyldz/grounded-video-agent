"""What does choosing the strategy from the question add? Computed from the stored clip scores, without the GPU.

Every strategy combines the same clip scores in a different way, so one scan run is enough to compare them. The
close looks of the loop depend on the strategy, so all variants are compared without them.
"""

from __future__ import annotations

import json

import numpy as np

from src.agent.scan import EPS, evidence_curves, window

# Relation that belongs to each question type of the dataset. The agent never sees these labels.
LABELS = {"CW": "cause", "CH": "during", "TC": "during", "TN": "after", "TP": "before"}


def answer_with(trace: list[dict], c: dict, relation: str | None) -> dict | None:
    """Prediction when the evidence is combined with the given relation; None if the question was not scanned."""
    glance = trace[0]
    scan = next((s for s in trace if s["step"] == "scan"), None)
    if scan is None:
        return None
    centres, options = np.array(scan["times"]), np.array(scan["options"])
    event = None if scan["event"] is None or relation is None else np.array(scan["event"])
    evidence = evidence_curves(options, event, centres, relation, c["horizon"], c["overlap"])
    belief = np.log(np.array(json.loads(glance["raw"])) + EPS) + c["evidence_weight"] * np.log(evidence.max(1) + EPS)
    answer, duration = int(belief.argmax()), glance["times"][0] + glance["times"][-1]
    return {"prediction": answer,
            "pred_segment": window(float(centres[evidence[answer].argmax()]), c["window_seconds"], duration)}


def variants(records: list[dict], traces: dict[str, list[dict]], c: dict) -> dict[str, list[dict]]:
    """Predictions of the same run under every strategy choice."""
    def rows(pick) -> list[dict]:
        return [{**r, **(answer_with(traces[r["qid"]], c, pick(r)) or {})} for r in records]

    def read(r: dict) -> str | None:  # what the agent read from the question
        return next((s["relation"] for s in traces[r["qid"]] if s["step"] == "scan"), None)

    def swap(new: str | None):  # another relation for questions about something at the same time
        return lambda r: new if read(r) in ("during", "cause") else read(r)

    return {"option only": rows(lambda r: None), "after/before only": rows(swap(None)), "during": rows(swap("during")),
            "cause": rows(swap("cause")), "from the label": rows(lambda r: LABELS.get(r["qtype"]))}
