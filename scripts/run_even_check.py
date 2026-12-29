"""Even looks with the check of the agent (src/even_check.py) on the LVBench parts of 15 and 30 minutes, next to finished runs.

  python scripts/run_even_check.py --model 7b --worker 0/2 --cut         on a Colab card, next to a second worker 1/2
  python scripts/run_even_check.py --model 35b --max-cost 0.90           over the API, this costs money
  add --try to see the number of questions without a model

The scan and the even looks are read from the stored runs, only the check is asked. --cut starts scripts/download_lvbench.py for
all workers, otherwise somebody else has to cut the parts. Each part is deleted once it is answered. Safe to resume.
Output: results/raw/even_check_<model>_w<worker>.jsonl with the name of the dataset in every line
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import src.lvbench  # noqa: E402, F401  (adds the LVBench sets to the loaders)
from run_long_search import config  # noqa: E402
from run_new_agent import Plain  # noqa: E402
from src.data.samples import LOADERS  # noqa: E402
from src.even_check import even_check  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.video.frames import Video  # noqa: E402

RAW = ROOT / "results" / "raw"


def stored(model: str, name: str) -> dict:
    """question -> record of the even looks, None for questions without a search."""
    files = [f for f in glob.glob(f"{RAW}/long_search_{model}*.jsonl") if ("15min" in f) == (name == "lvbench15") and "_5min" not in f]
    return {x["qid"]: x["even96"] for f in sorted(files) for x in map(json.loads, open(f, encoding="utf-8"))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["7b", "35b"], required=True)
    p.add_argument("--max-cost", type=float, default=0.0, help="dollars, for the 35b only")
    p.add_argument("--worker", default="0/1", help="number of this worker / number of workers")
    p.add_argument("--cut", action="store_true", help="download and cut the parts as well")
    p.add_argument("--try", action="store_true", dest="only_look")
    a = p.parse_args()
    worker, workers = map(int, a.worker.split("/"))
    data = Path(os.environ.get("AID401_DATA", ROOT / "data"))
    samples = {(n, s.qid): s for n in ("lvbench15", "lvbench30") for s in LOADERS[n](data)}
    even = {(n, q): r for n in ("lvbench15", "lvbench30") for q, r in stored(a.model, n).items()}
    assert set(even) == set(samples), "the stored runs are not complete"
    done = {(x["dataset"], x["qid"]) for f in RAW.glob(f"even_check_{a.model}_w*.jsonl") for x in map(json.loads, f.open(encoding="utf-8"))}
    left = [k for k in samples if k not in done]
    mine = [k for i, k in enumerate(samples) if i % workers == worker and k not in done]
    out = RAW / f"even_check_{a.model}_w{worker}.jsonl"
    print(a.model, "questions:", len(samples), "answered:", len(done), "to do here:", len(mine),
          "without a search:", sum(even[k] is None for k in mine), flush=True)
    if a.only_look or not mine:
        return
    lock = threading.Lock()

    def write(key: tuple, result: dict | None) -> None:
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"dataset": key[0], "qid": key[1], "even": result}) + "\n")

    for key in [k for k in mine if even[k] is None]:  # both methods keep the overview, no video is needed
        write(key, None)
        mine.remove(key)
    cutter = None
    if a.cut:
        wanted = {k for k in left if even[k]}
        skip = Path(tempfile.gettempdir()) / f"even_check_{a.model}_skip.txt"
        skip.write_text("\n".join(f"{n}/{q}.mp4" for n in ("lvbench", "lvbench15", "lvbench30") for _, q in samples if (n, q) not in wanted), encoding="utf-8")
        log = open(skip.with_suffix(".log"), "w")
        cutter = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "download_lvbench.py"), "--long", "--skip", str(skip),
                                   "--jobs", "2"], stdout=log, stderr=log)
    if a.model == "7b":
        model, threads = build_vlm(config("lvbench30")), 1
    else:
        import run_api as R
        model, threads = R.ApiVLM(384, a.max_cost, "qwen435b"), 5
    vlm = Plain(model)

    def one(key: tuple) -> None:
        cfg, s = config(key[0]), samples[key]
        with Video(s.video_path, cfg["model"]["frame_size"]) as video:
            result = even_check(s, video, vlm, cfg, even[key])
        write(key, result)
        s.video_path.unlink(missing_ok=True)

    total, quiet = len(mine), time.time()
    while mine and time.time() - quiet < 3600:
        over = cutter is not None and cutter.poll() is not None
        ready = [k for k in mine if samples[k].video_path.exists()][:10]
        with ThreadPoolExecutor(threads) as pool:
            jobs = {pool.submit(one, k): k for k in ready}
            for job in as_completed(jobs):
                if job.exception():  # nothing is lost: start the same command again
                    print(time.strftime("%H:%M"), jobs[job], repr(job.exception())[:300], flush=True)
                    if cutter:
                        cutter.terminate()
                    os._exit(1)
                mine.remove(jobs[job])
                quiet = time.time()
        if ready:
            print(time.strftime("%H:%M"), total - len(mine), "of", total, f"{getattr(model, 'cost', 0):.3f} dollars", flush=True)
        elif over:
            break
        time.sleep(1 if ready else 5)
    if cutter:  # the other workers still need the parts
        cutter.wait()
    print("finished, open:", len(mine))
    sys.exit(bool(mine))


if __name__ == "__main__":
    main()
