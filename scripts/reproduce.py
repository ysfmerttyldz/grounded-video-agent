"""Run the single pass, the even looks and the search agent again from the start and compare them with our stored results.

  python scripts/reproduce.py --dataset deveqa               all questions of a dataset with Qwen2.5-VL-7B on the local card
  python scripts/reproduce.py --dataset nextgqa --n 100      only the first 100 questions
  python scripts/reproduce.py --dataset lvbench30            needs the parts of scripts/download_lvbench.py --long

Our stored results are never read as an input and never changed. The new answers go to results/runs/reproduced/, so both
stay apart, and the table at the end shows them side by side on the same questions. No video is deleted. Safe to resume.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.deveqa  # noqa: E402, F401  (registers the dataset)
import src.lvbench  # noqa: E402, F401  (registers the datasets)
from src.config import data_root, load_config  # noqa: E402
from src.data.samples import LOADERS  # noqa: E402
from src.eval import analysis  # noqa: E402
from src.even_short import even_short  # noqa: E402
from src.long_search import even_looks, long_search  # noqa: E402
from src.models.vlm import Meter, build_vlm  # noqa: E402
from src.runner import run_id, run_method, select_samples  # noqa: E402
from src.video.frames import Video  # noqa: E402

SIZES = {"nextgqa": 1500, "deveqa": 300, "lvbench": 201, "lvbench15": 201, "lvbench30": 201}
METHODS = {"single": "Single pass", "even": "Even looks", "agent": "Search agent"}


def read(path: Path) -> dict:
    return {r["qid"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}


def answer(sample, vlm, cfg: dict, runs: Path) -> dict:
    """The three methods on one question. The agent and the even looks share the global view and the scan through the cache."""
    stored = {}
    for method in ("baseline", "adaptive"):  # the first looks of the earlier agent are a part of the scan
        run_method(method, [sample], vlm, None, cfg, out_root=runs)
        stored[method] = read(runs / run_id(method, cfg) / "preds.jsonl")[sample.qid]
    trace = read(runs / run_id("adaptive", cfg) / "traces.jsonl")[sample.qid]["trace"]
    model, cache = Meter(vlm), {}
    with Video(sample.video_path, cfg["model"]["frame_size"]) as video:
        length = video.duration
        agent = long_search(sample, video, model, cfg, trace, cache)
        if cfg["data"]["dataset"] in ("lvbench15", "lvbench30"):
            even = even_looks(sample, video, model, cfg, trace, cache)
        else:  # nothing to search below six minutes
            even = even_short(sample, video, model, cfg, trace, agent)
    # "where" and "how many" have no search, so both methods keep the overview
    results = {"single": stored["baseline"], "even": even or stored["adaptive"], "agent": agent or stored["adaptive"]}
    line = {"qid": sample.qid, "video": sample.video_id, "length": length, "answer": sample.answer, "segments": [list(s) for s in sample.segments]}
    for name, r in results.items():
        record = {sample.qid: {"prediction": r["prediction"], "pred_segment": r["pred_segment"]}}
        line[name] = analysis.with_five_seconds(record, {sample.qid: length})[sample.qid]
    return line


def compare(new: dict, ours: dict) -> str:
    """Acc and Acc@GQA of the new and of the stored answers on the questions that both have."""
    qids = [q for q in new if q in ours]
    lines = [f"{len(qids)} questions       Acc: new  stored    Acc@GQA: new  stored"]
    for key, name in METHODS.items():
        numbers = []
        for metric in ("Acc", "Acc@GQA"):
            for run in (new, ours):
                values = analysis.values({q: {**run[q], **run[q][key]} for q in qids if key in run[q]}, metric).values()
                numbers.append(f"{sum(values) / len(values):.1f}" if len(values) == len(qids) else "-")
        lines.append(f"{name:<18}{numbers[0]:>10}{numbers[1]:>8}{numbers[2]:>16}{numbers[3]:>8}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=SIZES, required=True)
    p.add_argument("--n", type=int, help="only the first questions")
    p.add_argument("--backend", choices=["qwen", "mock"], default="qwen", help="mock: a fake model that only tests the script")
    a = p.parse_args()
    cfg = load_config()
    cfg["model"]["backend"] = a.backend
    cfg["data"] |= {"dataset": a.dataset, "split": "test", "n": SIZES[a.dataset]}
    samples = LOADERS[a.dataset](data_root(cfg)) if a.dataset.startswith("lvbench") else select_samples(cfg)
    samples = samples[:a.n]
    runs = ROOT / "results" / "runs" / "reproduced"
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"{'mock_' if a.backend == 'mock' else ''}{a.dataset}.jsonl"
    done = read(out)
    left = [s for s in samples if s.qid not in done]
    missing = [s for s in left if not s.video_path.exists()]
    print(a.dataset, len(samples), "questions, answered:", len(done), "videos missing:", len(missing), flush=True)
    left = [s for s in left if s.video_path.exists()]
    if left:
        vlm = build_vlm(cfg)
        with out.open("a", encoding="utf-8") as f:
            for k, sample in enumerate(left, 1):
                done[sample.qid] = answer(sample, vlm, cfg, runs)
                f.write(json.dumps(done[sample.qid]) + "\n")
                f.flush()
                if k % 10 == 0:
                    print(k, "of", len(left), flush=True)
    if done:
        print(compare(done, read(ROOT / "results" / "raw" / "final" / f"7b_{a.dataset}.jsonl")))


if __name__ == "__main__":
    main()
