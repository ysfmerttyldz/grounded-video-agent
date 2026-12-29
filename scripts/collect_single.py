"""Keep the single passes of the 7B on the long LVBench parts, which were run on Colab, in one small file per length.

    python scripts/collect_single.py FOLDER     FOLDER has the copies of the runs from Colab (runs_w0, runs_w1, ...)

Output: results/raw/single_7b_lvbench.jsonl (5 minutes), single_7b_lvbench15.jsonl and single_7b_lvbench30.jsonl with the single pass and the first answer of the agent.
"""

import glob
import json
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
KEEP = ("prediction", "pred_segment")
COST = ("images", "calls", "input_tokens", "output_tokens", "model_seconds")


def rows(files) -> dict:
    return {row["qid"]: row for file in files for row in map(json.loads, open(file, encoding="utf-8"))}


for name in ("lvbench", "lvbench15", "lvbench30"):
    # the single pass on parts of 5 minutes was finished earlier and is stored in results/raw/runs
    single, first = (rows(glob.glob(f"{sys.argv[1]}/runs_w*/qwen_{name}_test_{m}_*/preds.jsonl") + glob.glob(f"{RAW}/runs/qwen_{name}_test_{m}_????????/preds.jsonl"))
                     for m in ("baseline", "adaptive"))
    both = {q: {"qid": q, "single": {k: single[q][k] for k in KEEP + COST}, "first": {k: first[q][k] for k in KEEP + COST}} for q in single if q in first}
    if name == "lvbench30":  # the first 109 questions have both answers in the file of their run
        for q, r in rows([RAW / "long_search_7b_colab.jsonl"]).items():
            both[q] = {"qid": q, "single": {k: r["single"][k] for k in KEEP}, "first": {k: r["agent21"][k] for k in KEEP}}
    if both:
        (RAW / f"single_7b_{name}.jsonl").write_text("".join(json.dumps(both[q]) + "\n" for q in sorted(both)), encoding="utf-8", newline="\n")
        print(name, len(both))
