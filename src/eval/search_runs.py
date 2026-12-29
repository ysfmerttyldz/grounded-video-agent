"""The stored runs of the search agent (src/long_search.py) next to the single pass, for the figures and tables of the report.

`load(model, dataset)` gives everything about one comparison. A run that is not finished yet gives the questions that it has
answered so far, and `complete` is False, so figures and tables can mark it. No GPU is needed.
"""

from __future__ import annotations

import glob
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

import src.deveqa  # noqa: F401  (registers the dataset)
import src.lvbench as lvbench
from src.agent.scan import EPS, evidence_curves, softmax, window
from src.config import ROOT, data_root, load_config
from src.data.samples import LOADERS
from src.eval import analysis

RAW = ROOT / "results" / "raw"
API = ROOT / "results" / "runs" / "api_parts"
MODELS = {"7b": "Qwen2.5-VL-7B", "35b": "Qwen4-35B"}
DATASETS = {"nextgqa": "NExT-GQA", "deveqa": "DeVE-QA", "lvbench": "LVBench, 5 min", "lvbench15": "LVBench, 15 min", "lvbench30": "LVBench, 30 min"}
SIZES = {("7b", "nextgqa"): 1500, ("35b", "nextgqa"): 200, ("7b", "deveqa"): 300, ("35b", "deveqa"): 300}  # LVBench: 201
SECONDS = {"lvbench": 300.0, "lvbench15": 900.0, "lvbench30": 1800.0}
FOLDERS_7B = {"nextgqa": ("qwen_nextgqa_test_baseline_703c3371", "qwen_nextgqa_test_adaptive_edd13556"),
              "deveqa": ("qwen_deveqa_test_baseline_ae9ca6dc", "qwen_deveqa_test_adaptive_8306f484")}
STEPS = ("scan", "search", "check")


def rows(files) -> dict:
    return {row["qid"]: row for file in files for row in map(json.loads, open(file, encoding="utf-8"))}


def parts(dataset: str, method: str, name: str = "preds") -> list[str]:
    split = "test"
    return glob.glob(f"{API}/*/qwen435b_{dataset}_{split}_{method}_*/{name}.jsonl")


def parameters() -> dict:
    return load_config()["scan"]


def stages(record: dict, relation: str | None, length: float) -> dict:
    """Answer and moment after the scan, after the search and after the check, from the stored scores (no new model call).

    The probabilities of the global view are not stored in every record. They follow from the final belief, because the belief is
    the global view times a known function of the scores.
    """
    c, trace = parameters(), record["trace"]
    relation = relation if trace[0]["event"] is not None else None

    def evidence(places: list[dict]) -> np.ndarray:
        events = np.array([p["event"] for p in places]) if relation else None
        return evidence_curves(np.array([p["options"] for p in places]).T, events, np.array([p["time"] for p in places]), relation,
                               c["horizon"], c.get("overlap", 0.0))

    def strength(e: np.ndarray) -> np.ndarray:
        return c["evidence_weight"] * np.log(e.max(1) + EPS)

    glance = np.log(np.array(record["belief"]) + 1e-300) - strength(evidence(trace))  # up to a constant
    before = [{**p, **p.get("first", {})} for p in trace]  # the scores before the check
    result = {"glance": softmax(glance)}
    for name, places in (("scan", [p for p in before if p["step"] == "scan"]), ("search", before)):
        e = evidence(places)
        belief = softmax(glance + strength(e))
        answer = int(belief.argmax())
        free = [i for i, p in enumerate(places) if name == "scan" or not p["open"]]  # places that were not cut into pieces
        best = max(free, key=lambda i: e[answer][i])
        result[name] = {"prediction": answer, "pred_segment": window(places[best]["time"], c["window_seconds"], length)}
    result["check"] = {k: record[k] for k in ("prediction", "pred_segment")}
    return result


@lru_cache(maxsize=None)
def load(model: str, dataset: str) -> dict | None:
    """single, search, even: question -> record with evidence of five seconds, own: the single pass with its own segments. None if there is no run yet."""
    long = dataset.startswith("lvbench")
    if long:
        minutes = {"lvbench": "_5min", "lvbench15": "_15min", "lvbench30": ""}[dataset]
        files = [f for f in glob.glob(f"{RAW}/long_search_{model}{minutes}*.jsonl") if minutes or "min" not in Path(f).name]
        stored = rows(sorted(files))
        # 30 minutes: only the two complete Colab runs count (109 + 92 questions). long_search_7b.jsonl is an unfinished local run of
        # 39 of the same questions. Own new runs belong to scripts/reproduce.py, which does not mix them with these files.
        if model == "7b" and dataset == "lvbench30":
            stored = {**rows([f for f in files if "_l4_" in f]), **rows([RAW / "long_search_7b_colab.jsonl"])}
        found = {q: {"new": r["long96"], "even": r.get("even96")} for q, r in stored.items()}
        samples = {s.qid: s for s in LOADERS[dataset](data_root(load_config()))}
        lengths = dict.fromkeys(samples, SECONDS[dataset])
    else:
        file = RAW / f"new_agent_{model}_{dataset}.jsonl"
        found = rows([file]) if file.exists() else {}
        samples = {s.qid: s for s in LOADERS[dataset](data_root(load_config()), "test")}
        lengths = {}
    if not found:
        return None
    if model == "35b":
        single, first = rows(parts(dataset, "baseline")), rows(parts(dataset, "adaptive"))
    elif not long:
        single, first = (rows([RAW / "runs" / f / "preds.jsonl"]) for f in FOLDERS_7B[dataset])
    else:
        file = RAW / f"single_7b_{dataset}.jsonl"  # written by scripts/collect_single.py
        if not file.exists():
            return None
        kept = rows([file])
        single, first = ({q: r[k] for q, r in kept.items()} for k in ("single", "first"))
    if not long:
        traces = parts(dataset, "adaptive", "traces") if model == "35b" else [RAW / "runs" / FOLDERS_7B[dataset][1] / "traces.jsonl"]
        lengths = {q: analysis.video_length(r["trace"]) for q, r in rows(traces).items()}
    full = lambda q, r: {**r, "qid": q, "answer": samples[q].answer, "segments": [list(s) for s in samples[q].segments]}  # noqa: E731
    qids = [q for q in found if q in single]
    # below six minutes the agent has no search, so its control is the one of the other short videos
    has_even = long and dataset != "lvbench"
    if not has_even:  # scripts/run_even_short.py and run_even_lvbench5.py, used once it has the same questions as the agent
        control = rows(glob.glob(f"{RAW}/even_short_{model}_{dataset}.jsonl") + glob.glob(f"{RAW}/even_short_{model}_{dataset}_w*.jsonl"))
        has_even = bool(control) and all(q in control for q in qids)
        for q in qids if has_even else []:
            found[q]["even"] = control[q]["even"]
    chosen = lambda q, k: {**full(q, first[q]), **{j: found[q][k][j] for j in ("prediction", "pred_segment") if found[q][k]}}  # noqa: E731
    size = SIZES.get((model, dataset), 201)
    own = {q: full(q, single[q]) for q in qids}  # the single pass with the segments that the model wrote
    return {"single": analysis.with_five_seconds(own, lengths), "own": own,
            "search": {q: chosen(q, "new") for q in qids}, "even": {q: chosen(q, "even") for q in qids} if has_even else None,
            "records": {q: found[q]["new"] for q in qids if found[q]["new"]}, "samples": samples, "lengths": lengths,
            "videos": {q: samples[q].video_id for q in qids}, "size": size, "complete": len(qids) == size}


def even_with_check(model: str, dataset: str, data: dict) -> dict | None:
    """question -> record of the even looks that got the same check as the agent (scripts/run_even_check.py). None until all are answered."""
    lines = [r for f in glob.glob(f"{RAW}/even_check_{model}_w*.jsonl") for r in map(json.loads, open(f, encoding="utf-8"))]
    found = {r["qid"]: r["even"] for r in lines if r["dataset"] == dataset}
    if not found or any(q not in found for q in data["search"]):
        return None
    # without a search, both methods give the same answer
    return {q: {**r, **{k: found[q][k] for k in ("prediction", "pred_segment")}} if found[q] else r for q, r in data["search"].items()}


def gain(data: dict, ours: dict, others: dict, metric: str = "Acc@GQA") -> tuple[float, float, float]:
    """Mean paired difference in points and its 95 % interval over videos."""
    mean, drawn = analysis.bootstrap(analysis.values(ours, metric), analysis.values(others, metric), data["videos"])
    return mean, *np.percentile(drawn, [2.5, 97.5])


def share(run: dict, metric: str = "Acc@GQA") -> float:
    return float(np.mean(list(analysis.values(run, metric).values())))
