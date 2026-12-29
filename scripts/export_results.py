"""Write the final results of the report as small, simple files. The notebook reads only these files.

    python scripts/export_results.py

results/raw/final/<model>_<dataset>.jsonl   one line per question: the true answer and evidence, and what every method returned
results/raw/final/index.json                size of every run, and if it is complete
results/raw/final/api_cost.json             dollars for 1,000 questions over the API, from the real bills

All segments already have the common length of five seconds. The raw records of the runs on the API are too large for the
repository, so this script needs the computer on which they were made. Run it again when a run is complete.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from make_search_figures import by_step  # noqa: E402
from make_search_tables import api_price  # noqa: E402
from src.eval.search_runs import DATASETS, MODELS, RAW, load, rows  # noqa: E402

OUT = RAW / "final"
COST = ("images", "calls", "input_tokens", "output_tokens", "model_seconds")


def measured_cost(model: str, dataset: str) -> dict:
    """question -> cost of the single pass and of the agent. Only the Colab runs of the 7B on long videos measured both."""
    minutes = {"lvbench15": "_15min", "lvbench30": ""}.get(dataset)
    kept = RAW / f"single_7b_{dataset}.jsonl"
    if model != "7b" or minutes is None or not kept.exists():
        return {}
    kept, extra = rows([kept]), rows(sorted(RAW.glob(f"long_search_7b{minutes}_l4_w*.jsonl")))
    cost = {}
    for q in kept.keys() & extra.keys():
        if "images" in kept[q]["single"]:  # the agent took its first looks from an earlier record, so both parts are added
            cost[q] = {"single": {k: kept[q]["single"][k] for k in COST},
                       "agent": {k: round(kept[q]["first"][k] + extra[q]["usage"][k], 3) for k in COST}}
    return cost


def even_with_check(model: str, dataset: str, data: dict) -> dict | None:
    """question -> answer of the even looks that got the same check as the agent. None until all questions are answered."""
    found = {r["qid"]: r["even"] for r in map(json.loads, (line for f in sorted(RAW.glob(f"even_check_{model}_w*.jsonl")) for line in open(f, encoding="utf-8")))
             if r["dataset"] == dataset}
    if not found or any(q not in found for q in data["search"]):
        return None
    return {q: found[q] or record for q, record in data["search"].items()}  # without a search, both give the same answer


def main() -> None:
    OUT.mkdir(exist_ok=True)
    index = {}
    for model in MODELS:
        for dataset in DATASETS:
            data = load(model, dataset)
            if data is None:
                continue
            steps, cost = by_step(data), measured_cost(model, dataset)
            runs = {"single": data["single"], "even": data["even"], "scan": steps["scan"], "search": steps["search"], "agent": data["search"],
                    "even_check": even_with_check(model, dataset, data)}
            lines = []
            for q in sorted(data["single"]):
                line = {"qid": q, "video": data["videos"][q], "length": round(data["lengths"][q], 2),
                        "answer": data["single"][q]["answer"], "segments": data["single"][q]["segments"]}
                for name, run in runs.items():
                    if run:
                        line[name] = {k: run[q][k] for k in ("prediction", "pred_segment")}
                line["own_segment"] = data["own"][q]["pred_segment"]  # the single pass as the model wrote it
                if q in data["records"]:  # did the agent look at a short place inside the true evidence?
                    line["seen"] = any(s <= p["time"] <= e for s, e in line["segments"] for p in data["records"][q]["trace"] if p["length"] < 10)
                if q in cost:
                    line["cost"] = cost[q]
                lines.append(json.dumps(line) + "\n")
            (OUT / f"{model}_{dataset}.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
            index[f"{model}_{dataset}"] = {"model": MODELS[model], "dataset": DATASETS[dataset], "answered": len(lines), "questions": data["size"]}
            print(f"{model} {dataset}: {len(lines)} of {data['size']}")
    (OUT / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    bill = json.loads((RAW / "api_billing.json").read_text(encoding="utf-8"))
    prices = {DATASETS[d]: dict(zip(("single", "agent"), (round(x, 4) for x in api_price(d)))) for d in ("nextgqa", "deveqa", "lvbench15")}
    out = {"model": MODELS["35b"], **{k: bill[k] for k in ("input_per_mtok", "output_per_mtok", "total_of_the_project")}, "dollars_per_1000_questions": prices}
    (OUT / "api_cost.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
