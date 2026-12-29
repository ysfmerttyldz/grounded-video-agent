"""The search agent for long videos with Qwen4-35B, next to scripts/run_long_search.py --half dev, which cuts the parts.

  python scripts/run_long_search_api.py --max-cost 0.95 [--length 15] [--half test] [--try]

The parts have 30 minutes and the questions are those of the development half, unless the options say something else. For
parts of 15 minutes and for the test half, scripts/download_lvbench.py has to cut the parts at the same time. Single pass, agent and zoom loop of this model are done already, so only the
new search, the even looks (for --length 5 those of src/even_short.py, in a file of their own) and the agent with 42 looks are asked. This costs money: the key comes from OPENROUTER_API_KEY.
"""

import argparse
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_api as R  # noqa: E402
from src.even_short import even_short  # noqa: E402
from src.long_search import even_looks, long_search  # noqa: E402
from src.video.frames import Video  # noqa: E402
from src.zoom_loop import agent_with  # noqa: E402

MODEL = "qwen435b"


class Plain:
    """The agent needs the probabilities only."""

    def __init__(self, api):
        self.api = api

    def choose_many(self, *a):
        return self.api.choose_many(*a).probs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-cost", type=float, required=True)
    p.add_argument("--try", action="store_true", dest="only_look")
    p.add_argument("--length", choices=["5", "15", "30"], default="30", help="minutes of a part")
    p.add_argument("--half", choices=["dev", "test"], default="dev")
    p.add_argument("--without-42", action="store_true", help="leave out the agent with 42 looks, which saves money")
    a = p.parse_args()
    NAME = "lvbench" if a.length == "5" else f"lvbench{a.length}"
    ending = ("" if a.length == "30" else f"_{a.length}min") + ("" if a.half == "dev" else "_test")
    OUT = ROOT / "results" / "raw" / f"long_search_35b{ending}.jsonl"
    EVEN = OUT.with_name(f"even_short_35b_lvbench_w{int(a.half == 'test')}.jsonl")
    cfg = R.config(MODEL, NAME)
    samples = R.questions(cfg)
    half = set(sorted({s.video_id for s in samples})[0 if a.half == "dev" else 1::2])
    mine = [s for s in samples if s.video_id in half]
    traces = {x["qid"]: x["trace"] for f in glob.glob(f"{R.PARTS}/*/{MODEL}_{NAME}_test_adaptive_*/traces.jsonl")
              for x in map(json.loads, open(f, encoding="utf-8"))}
    done = {x["qid"] for x in map(json.loads, OUT.open(encoding="utf-8"))} if OUT.exists() else set()
    print(NAME, a.half, len(half), "videos,", len(mine), "questions, with a record:", sum(s.qid in traces for s in mine), "answered:", len(done),
          "parts on the disk:", sum(s.video_path.exists() for s in mine), flush=True)
    if a.only_look:
        return
    api, lock, failures, quiet = R.ApiVLM(384, a.max_cost, MODEL), threading.Lock(), 0, time.time()

    def one(s) -> None:
        cache, trace = {}, traces[s.qid]
        with Video(s.video_path, cfg["model"]["frame_size"]) as video:
            result = {"qid": s.qid, "long96": long_search(s, video, Plain(api), cfg, trace, cache),
                      **({} if a.length == "5" else {"even96": even_looks(s, video, Plain(api), cfg, trace, cache)}),
                      **({} if a.without_42 else {"agent42": agent_with(s, video, Plain(api), cfg, trace, 42, cache)})}
            if a.length == "5":
                even = even_short(s, video, Plain(api), cfg, trace, result["long96"])
        if a.length == "5":
            with lock, EVEN.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"qid": s.qid, "even": even}) + "\n")
        with lock, OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        if ending:  # nobody else needs this part
            s.video_path.unlink(missing_ok=True)

    # The other script deletes a part after its own answer, so the parts are taken as soon as they are cut.
    while len(done) < len(mine) and time.time() - quiet < 3600:
        ready = [s for s in mine if s.qid not in done and s.video_path.exists()]
        with ThreadPoolExecutor(5) as pool:
            jobs = {pool.submit(one, s): s.qid for s in ready[:10]}
            for job in as_completed(jobs):
                if job.exception():
                    failures += 1
                    print(time.strftime("%H:%M"), jobs[job], repr(job.exception())[:200], flush=True)
                    if failures > 12 or isinstance(job.exception(), R.CostLimit) or " 40" in str(job.exception()):
                        os._exit(1)
                else:
                    done.add(jobs[job])
                    quiet = time.time()
        if ready:
            print(time.strftime("%H:%M"), len(done), "of", len(mine), f"{api.cost:.3f} dollars", flush=True)
        time.sleep(5)
    print("finished, open:", len(mine) - len(done))


if __name__ == "__main__":
    main()
