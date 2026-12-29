"""Small helpers for sections 8 to 11 of the notebook. They read stored predictions, no GPU is needed.

A "run" is a dictionary: question id -> record (answer, prediction, evidence segment, number of images, time, ...).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from src.agent.scan import window
from src.eval.adaptive import VARIANTS, replay
from src.eval.metrics import evaluate, outcomes
from src.runner import read_jsonl

RUNS = Path("results/raw/runs")
MEASURED = ("n_frames", "calls", "input_tokens", "output_tokens", "model_seconds", "total_seconds", "index_seconds", "peak_gpu_gb")


def find_run(dataset: str, method: str) -> Path | None:
    """Folder of the stored run with the most questions, or None. Folder names end with an 8-character code."""
    folders = list(RUNS.glob(f"qwen_{dataset}_{method}_????????"))
    if not folders:
        return None
    return max(folders, key=lambda folder: len(read_jsonl(folder / "preds.jsonl")))


def load_run(folder: Path | None) -> dict:
    """The records of a stored run."""
    if folder is None:
        return {}
    return {record["qid"]: record for record in read_jsonl(folder / "preds.jsonl")}


def load_clip_scores(folder: Path) -> tuple[dict, dict]:
    """What the full search saw for every question (all clip scores), and the settings of that run."""
    steps = {row["qid"]: row["trace"] for row in read_jsonl(folder / "traces.jsonl")}
    settings = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))["scan"]
    return steps, settings


def video_length(steps: list[dict]) -> float:
    """Length of the video in seconds. The first look uses the middles of 32 equal parts, so first + last = length."""
    times = steps[0]["times"]
    return times[0] + times[-1]


def with_five_seconds(run: dict, lengths: dict) -> dict:
    """The same run with evidence segments of 5 seconds. A missing segment becomes the middle of the video."""
    result = {}
    for qid, record in run.items():
        segment = record["pred_segment"]
        middle = sum(segment) / 2 if segment else lengths[qid] / 2
        result[qid] = {**record, "pred_segment": window(middle, 5.0, lengths[qid])}
    return result


def adaptive_from_scores(scan_run: dict, clip_scores: dict, settings: dict, variant: str = "adaptive", seed: int = 0,
                         use_event: bool = True, clips_change_answer: bool = True, smooth: float | None = None) -> dict:
    """The adaptive agent, or a control of it, on the stored clip scores of the full search.

    The search only receives the scores of the clips it asks for, so it behaves as in a live run. Questions without a
    clip search ("where", "how many") are answered in the same way by both agents, so their record is kept.
    """
    options = dict(VARIANTS[variant])
    if smooth is not None:
        options["smooth"] = smooth
    if not clips_change_answer:
        settings = {**settings, "evidence_weight": 0.0}
    result = {}
    for qid, record in scan_run.items():
        steps = clip_scores[qid]
        if not use_event:  # forget the event that the question names, and with it the order in time
            steps = [{**s, "relation": None, "event": None} if s["step"] == "scan" else s for s in steps]
        prediction = replay(qid, steps, settings, options, seed)
        # Time and tokens were measured for the full search, so they must not be read as the cost of this agent
        known = {key: value for key, value in record.items() if key not in MEASURED}
        result[qid] = {**known, **prediction} if prediction else record
    return result


def over_budget(clip_scores: dict) -> set:
    """Questions whose video has more clips than 96 images allow: (96 - 32 images of the first look) / 3 per clip = 21."""
    result = set()
    for qid, steps in clip_scores.items():
        for step in steps:
            if step["step"] == "scan" and len(step["times"]) > 21:
                result.add(qid)
    return result


def keep(run: dict, qids: set) -> dict:
    """Only the given questions."""
    return {qid: record for qid, record in run.items() if qid in qids}


def values(run: dict, metric: str = "Acc@GQA") -> dict:
    """The metric of every single question: 100 or 0."""
    return {qid: outcomes(record)[metric] for qid, record in run.items()}


def average_values(runs: list[dict], metric: str = "Acc@GQA") -> dict:
    """The metric of every question, averaged over repeated runs with different random seeds."""
    all_values = [values(run, metric) for run in runs]
    return {qid: float(np.mean([v[qid] for v in all_values])) for qid in all_values[0]}


def summary(run: dict) -> dict:
    """All metrics of a run (see src/eval/metrics.py)."""
    return evaluate(list(run.values()))


def bootstrap(ours: dict, others: dict, videos: dict | None = None, draws: int = 10_000) -> tuple[float, np.ndarray]:
    """Mean paired difference of two methods, and the same mean for many random draws of the videos.

    Videos are drawn and not questions, because questions about one video are not independent. In NExT-GQA the video is
    the first part of the question id; for the other datasets `videos` gives the video of every question.
    """
    sums, counts = {}, {}
    for qid in sorted(ours):
        video = videos[qid] if videos else qid.rsplit("_", 1)[0]
        sums[video] = sums.get(video, 0.0) + ours[qid] - others[qid]
        counts[video] = counts.get(video, 0) + 1
    s, n = np.array(list(sums.values())), np.array(list(counts.values()))
    drawn = np.random.default_rng(42).integers(0, len(s), size=(draws, len(s)))
    return s.sum() / n.sum(), s[drawn].sum(axis=1) / n[drawn].sum(axis=1)


def as_text(mean: float, drawn: np.ndarray) -> str:
    """'+8.6 [+6.0, +11.2]': the difference and its 95 % interval."""
    low, high = np.percentile(drawn, [2.5, 97.5])
    return f"{mean:+.1f} [{low:+.1f}, {high:+.1f}]"


def difference(ours: dict, others: dict, videos: dict | None = None) -> str:
    """Difference in Acc@GQA between two runs on the same questions, with its 95 % interval."""
    return as_text(*bootstrap(values(ours), values(others), videos))


def load_question_videos() -> dict:
    """Dataset -> question id -> video id, for the datasets whose question ids do not contain the video."""
    return json.loads(Path("results/raw/question_videos.json").read_text(encoding="utf-8"))
