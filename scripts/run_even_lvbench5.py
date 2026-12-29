"""The control with even looks (src/even_short.py) on the LVBench parts of 5 minutes with the 7B, after the search agent.

  python scripts/run_even_lvbench5.py --worker 0      questions of the first worker of scripts/colab_long_search.sh
  python scripts/run_even_lvbench5.py --worker 1      questions of the second worker, at the same time
  add --try to see the number of questions without a model

Only the 16 further looks are asked. The scan is taken from the record of the agent. The first worker cuts the parts for both,
and each part is deleted once it is answered. Safe to resume. Output: results/raw/even_short_7b_lvbench_w<worker>.jsonl
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import src.lvbench  # noqa: E402, F401  (adds the LVBench sets to the loaders)
from run_long_search import config, read  # noqa: E402
from run_new_agent import Plain  # noqa: E402
from src.data.samples import LOADERS  # noqa: E402
from src.even_short import even_short  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.video.frames import Video  # noqa: E402

RAW = ROOT / "results" / "raw"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worker", type=int, choices=[0, 1], required=True)
    p.add_argument("--try", action="store_true", dest="only_look")
    a = p.parse_args()
    cfg = config("lvbench")
    samples = {s.qid: s for s in LOADERS["lvbench"](Path(os.environ.get("AID401_DATA", ROOT / "data")))}
    agents = [read(RAW / f"long_search_7b_5min_w{w}.jsonl") for w in (0, 1)]
    outs = [RAW / f"even_short_7b_lvbench_w{w}.jsonl" for w in (0, 1)]
    todo = [[q for q in agent if q not in read(out)] for agent, out in zip(agents, outs)]
    mine, agent, out = todo[a.worker], agents[a.worker], outs[a.worker]
    print("questions:", len(agent), "to do:", len(mine), flush=True)
    if a.only_look or not mine:
        return
    with out.open("a", encoding="utf-8") as f:  # "where" and "how many": both methods keep the overview, no video is needed
        for q in [q for q in mine if agent[q]["long96"] is None]:
            f.write(json.dumps({"qid": q, "even": None}) + "\n")
            mine.remove(q)
    traces = {x["qid"]: x["trace"] for t in glob.glob(str(ROOT / "results" / f"runs_w{a.worker}" / "*lvbench_*" / "traces.jsonl"))
              for x in map(json.loads, open(t, encoding="utf-8")) if "adaptive" in t}
    cutter = None
    if a.worker == 0:
        wanted = {q for w in (0, 1) for q in todo[w] if agents[w][q]["long96"]}
        skip = Path(tempfile.gettempdir()) / "even_lvbench5_skip.txt"
        skip.write_text("\n".join(f"{folder}/{q}.mp4" for folder in ("lvbench", "lvbench15", "lvbench30") for q in samples
                                  if folder != "lvbench" or q not in wanted), encoding="utf-8")
        log = open(skip.with_suffix(".log"), "w")
        cutter = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "download_lvbench.py"), "--long", "--skip", str(skip),
                                   "--jobs", "2"], stdout=log, stderr=log)
    vlm, quiet, total = Plain(build_vlm(cfg)), time.time(), len(mine)
    while mine:
        over = cutter.poll() is not None if cutter else time.time() - quiet > 1800
        ready = [q for q in mine if samples[q].video_path.exists()]
        for q in ready[:5]:
            s, start = samples[q], time.perf_counter()
            with Video(s.video_path, cfg["model"]["frame_size"]) as video:
                even = even_short(s, video, vlm, cfg, traces[q], agent[q]["long96"])
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"qid": q, "even": even}) + "\n")
            mine.remove(q)
            quiet = time.time()
            s.video_path.unlink(missing_ok=True)
            print(time.strftime("%H:%M"), total - len(mine), "of", total, q, f"{time.perf_counter() - start:.0f} s", flush=True)
        if over and not ready:
            break
        if not ready:
            time.sleep(5)
    if cutter:  # the other worker still needs the parts
        cutter.wait()
    print("finished, open:", len(mine))
    sys.exit(bool(mine))


if __name__ == "__main__":
    main()
