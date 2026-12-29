"""The control with even looks (src/even_short.py) on NExT-GQA and DeVE-QA, after the search agent has answered the same questions.

  python scripts/run_even_short.py --model 7b --dataset deveqa                       on the local card
  python scripts/run_even_short.py --model 35b --dataset nextgqa --max-cost 0.60     over the API, this costs money
  add --try to see the number of questions without a model, and --n 20 for only the first ones

Only the 16 further looks are asked. The scan is taken from the record of the agent. Safe to resume.
Output: results/raw/even_short_<model>_<dataset>.jsonl
"""

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_api as R  # noqa: E402  (also registers the datasets)
from run_new_agent import RUNS_7B, Plain  # noqa: E402
from src.even_short import even_short  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.runner import select_samples  # noqa: E402
from src.video.frames import Video  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["7b", "35b"], required=True)
    p.add_argument("--dataset", choices=["nextgqa", "deveqa"], required=True)
    p.add_argument("--max-cost", type=float, default=0.0, help="dollars, for the 35b only")
    p.add_argument("--n", type=int, help="only the first questions")
    p.add_argument("--try", action="store_true", dest="only_look")
    a = p.parse_args()
    if a.model == "7b":  # the settings of the finished run
        folder = ROOT / "results" / "raw" / "runs" / RUNS_7B[a.dataset]
        cfg, files = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")), [str(folder / "traces.jsonl")]
        samples = select_samples(cfg)
    else:
        cfg = R.config("qwen435b", a.dataset)
        samples = R.questions(cfg)
        files = glob.glob(f"{R.PARTS}/*/qwen435b_{a.dataset}_{cfg['data']['split']}_adaptive_*/traces.jsonl")
    traces = {x["qid"]: x["trace"] for f in files for x in map(json.loads, open(f, encoding="utf-8"))}
    raw = ROOT / "results" / "raw"
    agent = {x["qid"]: x["new"] for x in map(json.loads, (raw / f"new_agent_{a.model}_{a.dataset}.jsonl").open(encoding="utf-8"))}
    out = raw / f"even_short_{a.model}_{a.dataset}.jsonl"
    done = {x["qid"] for x in map(json.loads, out.open(encoding="utf-8"))} if out.exists() else set()
    left = [s for s in samples[:a.n] if s.qid not in done and s.qid in agent]
    print(a.model, a.dataset, len(samples), "questions, answered:", len(done), "to do:", len(left), "without the agent:",
          sum(s.qid not in agent for s in samples), "without a video:", sum(not s.video_path.exists() for s in left), flush=True)
    if a.only_look or not left:
        return
    vlm = build_vlm(cfg) if a.model == "7b" else R.ApiVLM(384, a.max_cost, "qwen435b")
    start = time.time()

    def one(s) -> dict:
        with Video(s.video_path, cfg["model"]["frame_size"]) as video:
            return {"qid": s.qid, "even": even_short(s, video, Plain(vlm), cfg, traces[s.qid], agent[s.qid])}

    with ThreadPoolExecutor(1 if a.model == "7b" else 5) as pool, out.open("a", encoding="utf-8") as f:
        jobs = [pool.submit(one, s) for s in left]
        for k, job in enumerate(as_completed(jobs), 1):
            if job.exception():  # nothing is lost: start the same command again
                print(repr(job.exception())[:300], flush=True)
                os._exit(1)
            f.write(json.dumps(job.result()) + "\n")
            f.flush()
            if k % 10 == 0 or k == len(jobs):
                print(time.strftime("%H:%M"), len(done) + k, "of", len(done) + len(left), f"{(time.time() - start) / k:.1f} s per question",
                      f"{getattr(vlm, 'cost', 0):.3f} dollars", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
