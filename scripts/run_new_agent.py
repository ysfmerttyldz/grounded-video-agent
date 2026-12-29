"""The new search agent (src/long_search.py) on the short videos of NExT-GQA and DeVE-QA, next to finished runs.

  python scripts/run_new_agent.py --model 7b --dataset deveqa                       on the local card
  python scripts/run_new_agent.py --model 35b --dataset nextgqa --max-cost 0.60     over the API, this costs money
  add --worker 0/8 to answer every eighth question only, next to seven other workers (scripts/colab_new_agent.sh)
  add --try to see the number of questions without a model

Single pass and adaptive agent have answered the same questions already. Their scores are taken from the record of the agent, so
only the parts that it left out and the six closer looks are asked. Questions without a search in that record (such as "where")
get no new answer (null) and keep the answer of the adaptive agent. Safe to resume.
Output: results/raw/new_agent_<model>_<dataset>.jsonl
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
from src.long_search import long_search  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.runner import select_samples  # noqa: E402
from src.video.frames import Video  # noqa: E402

RUNS_7B = {"nextgqa": "qwen_nextgqa_test_adaptive_edd13556", "deveqa": "qwen_deveqa_test_adaptive_8306f484"}


class Plain:
    """The agent needs the probabilities only."""

    def __init__(self, vlm):
        self.vlm = vlm

    def choose_many(self, *a):
        return self.vlm.choose_many(*a).probs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["7b", "35b"], required=True)
    p.add_argument("--dataset", choices=RUNS_7B, required=True)
    p.add_argument("--max-cost", type=float, default=0.0, help="dollars, for the 35b only")
    p.add_argument("--n", type=int, help="only the first questions")
    p.add_argument("--worker", default="0/1", help="number of this worker / number of workers")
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
    worker, workers = map(int, a.worker.split("/"))
    ending = f"_w{worker}" if workers > 1 else ""  # every worker writes a file of its own
    out = ROOT / "results" / "raw" / f"new_agent_{a.model}_{a.dataset}{ending}.jsonl"
    done = {x["qid"] for x in map(json.loads, out.open(encoding="utf-8"))} if out.exists() else set()
    assert all(s.qid in traces for s in samples), "the finished run does not have all questions"
    left = [s for s in samples[:a.n][worker::workers] if s.qid not in done]
    print(a.model, a.dataset, len(samples), "questions, answered:", len(done), "to do:", len(left),
          "without a video:", sum(not s.video_path.exists() for s in left), flush=True)
    if a.only_look or not left:
        return
    vlm = build_vlm(cfg) if a.model == "7b" else R.ApiVLM(384, a.max_cost, "qwen435b")
    start = time.time()

    def one(s) -> dict:
        with Video(s.video_path, cfg["model"]["frame_size"]) as video:
            return {"qid": s.qid, "new": long_search(s, video, Plain(vlm), cfg, traces[s.qid])}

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
