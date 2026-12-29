"""Does another machine give the same predictions, and how fast is it? Repeats questions of published val runs.

    python scripts/check_machine.py --n 8
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT, load_config  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.runner import read_jsonl, run_method, select_samples  # noqa: E402

# published runs on the 100 before/after questions used for tuning (RTX 3060, Windows)
RUNS = {"baseline": ("baseline", "qwen_nextgqa_val_baseline_dense_1fps_85755245"), "scan": ("scan", "qwen_nextgqa_val_scan_4280d839")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=8)
    a = p.parse_args()
    cfg = load_config()
    cfg["data"].update(split="val", qtypes=["TN", "TP"], n=100)
    samples = select_samples(cfg)[:a.n]
    vlm = build_vlm(cfg)
    for name, (method, run) in RUNS.items():
        folder = ROOT / "results" / "raw" / "runs" / run
        stored = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        c = {**cfg, method: {**cfg[method], **stored[method]}}
        old = {r["qid"]: r for r in read_jsonl(folder / "preds.jsonl")}
        old_trace = {r["qid"]: r["trace"] for r in read_jsonl(folder / "traces.jsonl")}
        with tempfile.TemporaryDirectory() as tmp:
            _, rows = run_method(method, samples, vlm, None, c, "check", Path(tmp))
            traces = {r["qid"]: r["trace"] for r in read_jsonl(next(Path(tmp).glob("*/traces.jsonl")))}
        seconds = [r["total_seconds"] for r in rows[1:]]  # the first question also warms up the card
        before = [old[r["qid"]]["total_seconds"] for r in rows[1:]]
        print(f"\nCHECK {name}: same answer {sum(r['prediction'] == old[r['qid']]['prediction'] for r in rows)}/{len(rows)}, "
              f"seconds per question {np.mean(seconds):.1f} (RTX 3060: {np.mean(before):.1f}), "
              f"memory {max(r['peak_gpu_gb'] for r in rows):.1f} GB")
        if method == "scan":
            d = np.concatenate([np.abs(np.array(traces[q][1]["options"]) - np.array(old_trace[q][1]["options"])).ravel()
                                for q in traces])
            same = sum(r["pred_segment"] == old[r["qid"]]["pred_segment"] for r in rows)
            print(f"CHECK clip scores: mean difference {d.mean():.3f}, largest {d.max():.3f}; same evidence {same}/{len(rows)}")
    print("CHECK DONE")


if __name__ == "__main__":
    main()
