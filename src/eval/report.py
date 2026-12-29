"""What the figures and tables of the report share: the drawing style, the names of the methods and the stored runs.

Used by scripts/make_figures.py and scripts/make_tables.py, so that both always show the same numbers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.eval import analysis

WIDTH = 5.5  # inches, the text width of the ICLR style

# Every method keeps its colour and its marker in all figures
BLUE, LIGHT_BLUE, ORANGE, GREEN, GRAY = "#257de0", "#9dc8f7", "#f47230", "#00b894", "#8a8a8a"
TEXT, SOFT_TEXT, LABEL, INPUT = "#000000", "#444444", "#8b1a1a", "#7a28c7"  # INPUT: dashed boxes around input and output
COLOURS = {"Adaptive agent": BLUE, "Full search": GREEN, "Single pass, whole video": GRAY, "Single pass, 32 frames": ORANGE}
MARKERS = {"Adaptive agent": "o", "Full search": "s", "Single pass, whole video": "^", "Single pass, 32 frames": "D"}

STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
         "axes.titlesize": 8, "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": TEXT, "grid.color": "#cfcfcf", "grid.linestyle": "--",
         "grid.linewidth": 0.5, "axes.axisbelow": True, "hatch.linewidth": 0.6, "pdf.fonttype": 42}  # 42: real fonts in the PDF

# Method -> name in the folder of the run, in the order of the tables
FILES = {"Question only": "blind", "Single pass, 32 frames": "baseline", "Single pass, whole video": "baseline_dense_1fps",
         "Full search": "scan", "Adaptive agent": "adaptive"}
DATASETS = {"NExT-GQA": "nextgqa_test", "DeVE-QA": "deveqa_test"}


def save(fig, name: str, folder: Path = Path("report/figures")) -> None:
    """PDF for the report, PNG for the README and the video. The figure keeps its exact size, so letters are equal in all figures."""
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", dpi=400)  # dpi: of the video frames, the rest is vector graphics
    fig.savefig(folder / f"{name}.png", dpi=300)
    plt.close(fig)
    print("written:", folder / f"{name}.pdf")


@lru_cache(maxsize=None)
def load_dataset(name: str) -> dict:
    """Everything about one dataset.

    runs      method -> records with evidence segments of 5 seconds, as in the main comparison
    own       the same with the segments that the methods returned
    live      runs with measured time (the adaptive agent may have been measured on fewer questions)
    computed  True as long as the adaptive agent is computed from the stored clip scores of the full search
    """
    key = DATASETS[name]
    folder = analysis.find_run(key, "scan")
    scan = analysis.load_run(folder)
    scores, settings = analysis.load_clip_scores(folder)
    lengths = {qid: analysis.video_length(steps) for qid, steps in scores.items()}
    live = {method: analysis.load_run(analysis.find_run(key, file)) for method, file in FILES.items()}
    # Only runs on all questions (some methods were run on 300 questions of NExT-GQA for a smaller comparison)
    live = {method: run for method, run in live.items() if run and (len(run) == len(scan) or method == "Adaptive agent")}
    own = dict(live)
    computed = len(live.get("Adaptive agent", {})) < len(scan)
    if computed:
        own["Adaptive agent"] = analysis.adaptive_from_scores(scan, scores, settings)
    runs = {method: analysis.with_five_seconds(run, lengths) for method, run in own.items()}
    for method, run in runs.items():
        assert set(run) == set(scan), f"{name}, {method}: not the same questions"
    return {"runs": runs, "own": own, "live": live, "computed": computed, "scan": scan, "scores": scores, "settings": settings,
            "lengths": lengths, "videos": analysis.load_question_videos().get(key.split("_")[0])}


def same_budget(name: str) -> dict:
    """Methods with about 96 images, on the questions whose video has more clips than this budget allows."""
    data = load_dataset(name)
    single = data["runs"]["Single pass, whole video"]
    if name == "NExT-GQA":  # here a single pass with exactly 96 frames was run on 500 questions
        single = analysis.with_five_seconds(analysis.load_run(analysis.find_run("nextgqa_test", "baseline_uniform_96")), data["lengths"])
    even = analysis.adaptive_from_scores(data["scan"], data["scores"], data["settings"], variant="uniform clips")
    qids = analysis.over_budget(data["scores"]) & set(single)
    return {name: analysis.keep(run, qids) for name, run in (("single", single), ("even", even), ("adaptive", data["runs"]["Adaptive agent"]))}
