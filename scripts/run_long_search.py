"""The search agent for long videos (src/long_search.py) with Qwen2.5-VL-7B on LVBench parts of 30 minutes, on the local card.

  python scripts/run_long_search.py --half dev      20 videos, 109 questions: the only half on which settings may change
  python scripts/run_long_search.py --half test     19 videos, 92 questions: once, with frozen settings
  add --length 15 for the parts of 15 minutes (without the adaptive agent with 42 looks, to save time); --half both for all 201
  add --length 5 for the parts of 5 minutes (also without the even looks: no part is long enough to be searched there)
  add --try to see the settings without a model
  add --worker 0/6 to answer every sixth question only, next to five other workers (scripts/colab_long_search.sh)

Every question gets: single pass, adaptive agent (21 looks), long search (96), even looks (96), adaptive agent (42).
The parts are downloaded and cut by scripts/download_lvbench.py, and each one is deleted once it is answered (--keep: they stay, which
needs much more disk space). Safe to resume.

This script made our stored results, and the tables of the report read only those files. To repeat the experiment, use
scripts/reproduce.py, which keeps new answers apart from the stored ones and compares both.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.lvbench  # noqa: E402, F401  (adds the LVBench sets to the loaders)
from src.config import load_config  # noqa: E402
from src.data.samples import LOADERS  # noqa: E402
from src.long_search import even_looks, long_search  # noqa: E402
from src.models.vlm import Meter, build_vlm  # noqa: E402
from src.runner import run_id, run_method  # noqa: E402
from src.video.frames import Video  # noqa: E402
from src.zoom_loop import agent_with  # noqa: E402


def config(name: str) -> dict:
    cfg = load_config()
    cfg["data"] |= {"dataset": name, "split": "test", "n": 201}
    return cfg


def read(path: Path) -> dict:
    return {x["qid"]: x for x in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}


def answer(sample, vlm, cfg: dict, runs: Path) -> dict:
    """All methods on one question. The cache keeps scores that two methods need."""
    for method in ("baseline", "adaptive"):
        run_method(method, [sample], vlm, None, cfg, out_root=runs)
    trace = read(runs / run_id("adaptive", cfg) / "traces.jsonl")[sample.qid]["trace"]
    cache, model, result = {}, Meter(vlm), {"qid": sample.qid}
    with Video(sample.video_path, cfg["model"]["frame_size"]) as video:
        result["long96"] = long_search(sample, video, model, cfg, trace, cache)
        result["usage"] = dict(model.usage)  # the looks of the long search that were not in the record of the agent
        if cfg["data"]["dataset"] != "lvbench":
            result["even96"] = even_looks(sample, video, model, cfg, trace, cache)
        if cfg["data"]["dataset"] == "lvbench30":
            result["agent42"] = agent_with(sample, video, model, cfg, trace, 42, cache)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--half", choices=["dev", "test", "both"], required=True)
    p.add_argument("--length", choices=["5", "15", "30"], default="30", help="minutes of a part")
    p.add_argument("--try", action="store_true", dest="only_look")
    p.add_argument("--keep", action="store_true", help="do not delete the answered parts")
    p.add_argument("--worker", default="0/1", help="number of this worker / number of workers")
    a = p.parse_args()
    worker, workers = map(int, a.worker.split("/"))
    name = "lvbench" if a.length == "5" else f"lvbench{a.length}"
    out = ROOT / "results" / "raw" / f"long_search_7b{'' if a.length == '30' else f'_{a.length}min'}.jsonl"
    runs = ROOT / "results" / "runs"
    if workers > 1:  # every worker writes files of its own
        out, runs = out.with_name(f"{out.stem}_w{worker}.jsonl"), ROOT / "results" / f"runs_w{worker}"
    data, cfg = Path(os.environ.get("AID401_DATA", ROOT / "data")), config(name)
    samples = LOADERS[name](data)
    videos = sorted({s.video_id for s in samples})[1 if a.half == "test" else 0::1 if a.half == "both" else 2]
    mine = [s for s in samples if s.video_id in videos]
    wanted_by_all, mine = mine, mine[worker::workers]
    done = set(read(out))
    print(name, a.half, len(videos), "videos,", len(mine), "questions, answered:", len(done & {s.qid for s in mine}), flush=True)
    if a.only_look:
        return
    # Everything that this half does not need is skipped by the cutter.
    wanted = {(name, s.qid) for s in wanted_by_all if s.qid not in done}
    skip = Path(tempfile.gettempdir()) / "long_search_skip.txt"
    skip.write_text("\n".join(f"{folder}/{s.qid}.mp4" for folder in ("lvbench", "lvbench15", "lvbench30") for s in samples
                              if (folder, s.qid) not in wanted), encoding="utf-8")
    cutter = None
    if worker == 0:  # the first worker cuts the parts for all of them
        log = open(skip.with_suffix(".log"), "w")
        cutter = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "download_lvbench.py"), "--long", "--skip", str(skip),
                                   "--jobs", str(max(2, workers))], stdout=log, stderr=log)
    quiet = time.time()
    failures: dict[str, int] = {}
    try:
        vlm = build_vlm(cfg)
        while True:
            over = cutter.poll() is not None if cutter else time.time() - quiet > 1800
            ready = [s for s in mine if s.qid not in done and s.video_path.exists() and failures.get(s.qid, 0) < 3]
            for s in ready[:5]:
                start = time.perf_counter()
                try:
                    result = answer(s, vlm, cfg, runs)
                except Exception as e:
                    failures[s.qid] = failures.get(s.qid, 0) + 1
                    print(s.qid, repr(e)[:200], flush=True)
                    continue
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result) + "\n")
                done.add(s.qid)
                quiet = time.time()
                if not a.keep:
                    s.video_path.unlink(missing_ok=True)
                print(time.strftime("%H:%M"), len(done), s.qid, f"{time.perf_counter() - start:.0f} s", flush=True)
            if over and not ready:
                break
            if not ready:
                time.sleep(5)
        if cutter:  # the other workers still need the parts
            cutter.wait()
    finally:
        if cutter:
            cutter.terminate()
    left = [s.qid for s in mine if s.qid not in done]
    print("finished, open:", len(left), "| the cutter ended with", cutter.returncode if cutter else "-")
    sys.exit(bool(left))


if __name__ == "__main__":
    main()
