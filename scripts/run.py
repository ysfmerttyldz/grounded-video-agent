"""Run the baseline, the agent or an ablation from the command line.

    python scripts/run.py --method baseline
    python scripts/run.py --method agent --split test --n 500
    python scripts/run.py --method agent --ablation no_search
    python scripts/run.py --method agent --backend mock --n 3     # plumbing check, no GPU needed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.deveqa  # noqa: E402, F401  (registers the dataset)
import src.lvbench  # noqa: E402, F401  (registers the dataset)
import src.unused  # noqa: E402, F401  (registers the dataset)
from src.config import apply_ablation, load_config  # noqa: E402
from src.data.samples import LOADERS  # noqa: E402
from src.models.vlm import build_vlm  # noqa: E402
from src.runner import METHODS, build_retriever, run_method, select_samples  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                fromfile_prefix_chars="@")  # @file: arguments from a file, one per line
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--ablation", help="name from `ablations` (agent) or `baseline_variants` (baseline) in the config")
    p.add_argument("--dataset", choices=LOADERS)
    p.add_argument("--split")
    p.add_argument("--n", type=int)
    p.add_argument("--holdout-from", type=int, help="leave out the videos of the tuning subset of this size")
    p.add_argument("--within", type=int, help="draw the questions from the subset of this size")
    p.add_argument("--qtypes", nargs="+", help="only these NExT-GQA question types, for example TN TP")
    p.add_argument("--new-videos", action="store_true", help="leave out all videos of `used_on_val` in the config")
    p.add_argument("--fresh", action="store_true", help="like --new-videos, and also without the 200 questions drawn by it")
    p.add_argument("--model", metavar="NAME@REVISION", help="another checkpoint of the same model family")
    p.add_argument("--backend", choices=["qwen", "mock"])
    a = p.parse_args()

    cfg = load_config()
    if a.ablation and a.ablation not in cfg[{"baseline": "baseline_variants", "scan": "scan_variants",
                                      "grounded": "grounded_variants"}.get(a.method, "ablations")]:
        p.error(f"{a.ablation} is not a variant of {a.method}")
    cfg = apply_ablation(cfg, a.ablation)
    used = cfg["used_on_val"]
    exclude = [*used, {"n": 200, "exclude": used}] if a.fresh else used if a.new_videos else None
    for section, key, value in [("data", "dataset", a.dataset), ("data", "split", a.split),
                                ("data", "n", a.n), ("data", "holdout_from", a.holdout_from),
                                ("data", "qtypes", a.qtypes), ("data", "within", a.within),
                                ("data", "exclude", exclude),
                                ("model", "backend", a.backend)]:
        if value is not None:
            cfg[section][key] = value

    if a.model:
        cfg["model"]["name"], _, cfg["model"]["revision"] = a.model.partition("@")
        if not cfg["model"]["revision"]:
            p.error("--model needs the exact version: name@revision")

    samples = select_samples(cfg)
    retriever = build_retriever(cfg) if a.method == "agent" or cfg["baseline"]["frames"] == "siglip" else None
    metrics, _ = run_method(a.method, samples, build_vlm(cfg), retriever, cfg, a.ablation)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
