"""Draw the figures of the search agent from its stored runs. No GPU is needed.

    python scripts/make_search_figures.py              all figures
    python scripts/make_search_figures.py zoom results only these

Every number comes from src/eval/search_runs.py. Runs that are not finished yet are marked with a dagger and named on the
screen, so the same command gives the final figures once all runs are complete. The few video frames are in report/figures/frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.report import BLUE, GRAY, GREEN, INPUT, LABEL, LIGHT_BLUE, ORANGE, SOFT_TEXT, STYLE, WIDTH, save  # noqa: E402
from src.eval.search_runs import DATASETS, MODELS, STEPS, gain, load, parameters, share, stages  # noqa: E402
from src.parsing import choose_strategy  # noqa: E402

plt.rcParams.update(STYLE)
FRAMES = Path("report/figures/frames")
CASE = "iA_69g87Ilw_3025"  # What is in the bedside table's drawer? (30 minutes, 7B)
EVIDENCE = "#2e9e5b"


def frame(second: float) -> np.ndarray:
    return plt.imread(FRAMES / f"drawer_{second:07.1f}.jpg")


def clock(second: float) -> str:
    return f"{int(second) // 60}:{int(second) % 60:02d}"


def canvas(height: float):
    """An empty figure whose unit is 1/20 inch in both directions, so nothing is stretched."""
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH * 20)
    ax.set_ylim(0, height * 20)
    ax.axis("off")
    return fig, ax


def picture(ax, image, x: float, y: float, width: float, edge: str = "white", line: float = 0.8) -> float:
    """An image with its lower left corner at (x, y). Gives its height."""
    tall = width * image.shape[0] / image.shape[1]
    ax.imshow(image, extent=(x, x + width, y, y + tall), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((x, y), width, tall, fill=False, edgecolor=edge, linewidth=line, zorder=4))
    return tall


# ----------------------------------------------------------------------------------------------------------- zoom


def draw_zoom() -> None:
    """One real search: 30 minutes, 38 seconds, 9 seconds, 5 seconds."""
    data = load("7b", "lvbench30")
    record, sample, single = data["records"][CASE], data["samples"][CASE], data["single"][CASE]
    answer, trace, length = record["prediction"], record["trace"], 1800.0
    support = lambda p: p.get("first", p)["options"][answer]  # noqa: E731  (the score of the first look)
    scan = [p for p in trace if p["step"] == "scan"]
    best = max(scan, key=support)  # the part that is followed in the picture
    pieces = sorted((p for p in trace if p["step"] == "search" and p["part"] == best["part"] and 9 < p["length"] < 10), key=lambda p: p["time"])
    piece = max(pieces, key=support)
    halves = sorted((p for p in trace if p["step"] == "search" and abs(p["time"] - piece["time"]) < piece["length"] / 2 and p["length"] < 5),
                    key=lambda p: p["time"])

    fig, ax = canvas(2.85)
    left, right = 11.6, 106.6
    x = lambda t: left + (right - left) * t / length  # noqa: E731

    def name(y: float, title: str, *lines: str) -> None:
        """The name of a row, with one or two small lines below it."""
        top = y + 1.15 * len(lines)
        ax.text(left - 1.6, top, title, ha="right", va="center", color=LABEL, fontsize=7.8)
        for k, text in enumerate(lines, 1):
            ax.text(left - 1.6, top - 2.4 * k, text, ha="right", va="center", color=SOFT_TEXT, fontsize=6.3)

    # The video
    seconds = [75.0, 225.0, 375.0, 675.0, 975.0, 1275.0, 1425.0, 1725.0]
    step = (right - left) / len(seconds)
    for k, t in enumerate(seconds):
        tall = picture(ax, frame(t), left + k * step + 0.3, 49.9, step - 0.6)
    name(49.9 + tall / 2, "Video", "30 minutes")

    # Scan: one bar for every part
    base, scale = 36.8, 15.0
    for p in scan:
        opened = p["open"]
        ax.add_patch(Rectangle((x(p["time"]) - 0.85, base), 1.7, max(scale * support(p), 0.25), facecolor=BLUE if opened else "#c9cfd6", linewidth=0))
    ax.plot([left, right], [base, base], color="black", linewidth=0.7)
    for minute in range(0, 31, 5):
        ax.plot([x(60 * minute)] * 2, [base, base - 0.6], color="black", linewidth=0.7)
        ax.text(x(60 * minute), base - 1.1, f"{minute} min" if minute else "0", ha="center", va="top", fontsize=6.3, color=SOFT_TEXT)
    name(base + 4.4, "Scan", "48 parts", "of 38 s")
    wrong = sum(single["pred_segment"]) / 2
    ax.plot([x(wrong)] * 2, [base, base + 7.6], color=ORANGE, linewidth=1.1, linestyle=(0, (2, 1.4)))
    ax.text(x(wrong) - 0.8, base + 8.0, f"single pass: {clock(wrong)}", ha="center", va="bottom", fontsize=6.8, color=ORANGE)
    ax.text(x(best["time"]) + 1.8, base + scale * support(best) - 1.2, f"score {support(best):.2f}", ha="left", va="center", fontsize=6.8, color=BLUE)

    for start, end in sample.segments:  # the annotated evidence
        ax.add_patch(Polygon([(x((start + end) / 2), base + scale * support(best) + 0.6), (x((start + end) / 2) - 0.8, base + scale * support(best) + 2.0),
                              (x((start + end) / 2) + 0.8, base + scale * support(best) + 2.0)], closed=True, facecolor=EVIDENCE, linewidth=0))
        ax.text(x((start + end) / 2) + 1.4, base + scale * support(best) + 1.5, "true evidence", ha="left", va="center", fontsize=6.8, color=EVIDENCE)

    # Search: the four pieces of the best part
    wide, low = 18.0, 19.6
    tall = wide * 226 / 400
    span = 4 * wide + 3 * 1.6
    start = (left + right) / 2 - span / 2
    ax.add_patch(Polygon([(x(best["time"]) - 0.85, base), (x(best["time"]) + 0.85, base), (start + span, low + tall + 0.4), (start, low + tall + 0.4)],
                         closed=True, facecolor=LIGHT_BLUE, alpha=0.32, linewidth=0, zorder=0))
    images = {830: 829.7, 839: 839.1, 848: 848.4, 858: 857.8}
    for k, p in enumerate(pieces):
        a, chosen = start + k * (wide + 1.6), p is piece
        picture(ax, frame(images[round(p["time"])]), a, low, wide, edge=BLUE if chosen else "#7d8790", line=1.8 if chosen else 0.7)
        ax.text(a + wide / 2, low - 0.9, f"{clock(p['time'])}   score {support(p):.2f}", ha="center", va="top", fontsize=6.5, color=BLUE if chosen else SOFT_TEXT)
    name(low + tall / 2, "Search", "4 pieces", "of 9 s")

    # Check: the two halves, and the answer
    small, floor = 16.0, 3.4
    short = small * 226 / 400
    centre = start + 3 * (wide + 1.6) + wide / 2
    first = min(centre - small - 0.8, right - 2 * small - 1.6)
    ax.add_patch(Polygon([(centre - wide / 2, low - 2.9), (centre + wide / 2, low - 2.9), (first + 2 * small + 1.6, floor + short + 0.4), (first, floor + short + 0.4)],
                         closed=True, facecolor=LIGHT_BLUE, alpha=0.32, linewidth=0, zorder=0))
    begin, end = record["pred_segment"]
    for k, (p, t) in enumerate(zip(halves, (855.5, 860.2))):
        found = begin < p["time"] < end
        a = first + k * (small + 1.6)
        picture(ax, frame(t), a, floor, small, edge=EVIDENCE if found else "#7d8790", line=2.0 if found else 0.7)
        ax.text(a + small / 2, floor - 0.8, f"{clock(p['time'])}   score {p['options'][answer]:.2f}", ha="center", va="top", fontsize=6.5, color=EVIDENCE if found else SOFT_TEXT)
    name(floor + short / 2, "Check", "5 s with", "8 frames")
    ax.add_patch(FancyBboxPatch((left, floor - 0.6), first - left - 5.5, short + 1.2, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#f4f5f7",
                                edgecolor=INPUT, linestyle="--", linewidth=0.8))
    middle = left + (first - left - 5.5) / 2
    ax.text(middle, floor + short - 1.3, f"{sample.question}?", ha="center", va="center", fontsize=7, style="italic")
    ax.text(middle, floor + short / 2 + 0.1, sample.options[answer], ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(middle, floor + 1.4, f"evidence: {clock(begin)} – {clock(end)}", ha="center", va="center", fontsize=7, color=EVIDENCE)
    ax.annotate("", xy=(first - 5.3, floor + short / 2), xytext=(first - 0.7, floor + short / 2),
                arrowprops={"arrowstyle": "-|>,head_width=0.18,head_length=0.35", "color": "black", "linewidth": 1, "shrinkA": 0, "shrinkB": 0})
    save(fig, "fig_zoom")


# ------------------------------------------------------------------------------------------------------- overview


def draw_overview() -> None:
    """The steps of the agent from left to right, and how many images each of them uses."""
    data = load("7b", "lvbench30")
    record = data["records"][CASE]
    scan = [p for p in record["trace"] if p["step"] == "scan"]
    fig, ax = canvas(1.95)
    low, tall = 11.0, 24.0  # all boxes stand on the same line and have the same height
    middle = low + tall / 2

    def box(x, width, title, edge="black", fill="white", style="-", line=0.8):
        ax.add_patch(FancyBboxPatch((x, low), width, tall, boxstyle="round,pad=0,rounding_size=1.5", facecolor=fill, edgecolor=edge, linestyle=style, linewidth=line))
        ax.text(x + width / 2, low + tall + 1.2, title, ha="center", va="bottom", fontsize=7.8, color=LABEL)

    def write(x, y, text, size=6.3, **more):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, linespacing=1.25, **more)

    def arrow(start, end, **more):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>,head_width=0.18,head_length=0.35", "color": "black", "linewidth": 1,
                                                          "shrinkA": 0, "shrinkB": 0, **more})

    # Input
    box(0.4, 19, "Input", edge=INPUT, style="--")
    for k, t in enumerate((75.0, 675.0, 1275.0, 1725.0)):
        picture(ax, frame(t), 1.6 + (k % 2) * 8.5, middle + (6.4 if k < 2 else 1.3), 8.1)
    write(9.9, middle - 2.0, "What is in the bedside\ntable's drawer?", 5.9, style="italic")
    for k, text in enumerate(("A  Disposable slippers", "B  Landline", "C  Tissue   D  …")):
        ax.text(1.6, middle - 5.6 - 2.2 * k, text, ha="left", va="center", fontsize=5.7)

    # Global view: the belief before the search
    box(22.4, 14, "Global view")
    for k in range(8):
        ax.add_patch(Rectangle((23.8 + k * 1.42, middle + 6.6), 1.1, 3.4, facecolor="#dfe4ea", edgecolor="#5c6670", linewidth=0.4))
    write(29.4, middle + 4.0, "32 frames of\nthe whole video")
    c = parameters()
    relation = choose_strategy(data["samples"][CASE].question, c["why"], c["use_during"], c["overview"])[0]
    glance = stages(record, relation, 1800.0)["glance"]
    for k, value in enumerate(glance):
        ax.add_patch(Rectangle((24.3 + k * 2.75, middle - 8.6), 1.9, 8.0 * value, facecolor="#fbe08a", edgecolor="black", linewidth=0.5))
        write(25.25 + k * 2.75, middle - 10.1, "ABCD"[k], 5.8)
    ax.plot([23.6, 35.2], [middle - 8.6] * 2, color="black", linewidth=0.6)
    write(29.4, middle - 0.1, "first belief", 6.0, color=SOFT_TEXT)

    # Scan
    box(39.4, 14, "Scan")
    write(46.4, middle + 7.6, "a short look at\nevery part")
    for k, p in enumerate(scan):
        value = p.get("first", p)["options"][record["prediction"]]
        ax.add_patch(Rectangle((40.6 + k * 0.242, middle - 6.0), 0.2, max(0.35, 17 * value), facecolor=BLUE if p["open"] else "#b9c1c9", linewidth=0))
    ax.plot([40.4, 52.5], [middle - 6.0] * 2, color="black", linewidth=0.6)
    write(46.4, middle - 8.6, "up to 48 parts,\n3 frames each", 6.0, color=SOFT_TEXT)

    # Search: the loop over the list of places
    box(56.4, 21.6, "Search", edge=BLUE, fill="#f3f8fe", line=1.2)
    for x, title, colour in ((57.4, "best place", "#c9dcf3"), (68.4, "its pieces", "#cfe8cf")):
        ax.add_patch(FancyBboxPatch((x, middle + 4.4), 8.6, 4.4, boxstyle="round,pad=0,rounding_size=0.8", facecolor=colour, edgecolor="black", linewidth=0.6))
        write(x + 4.3, middle + 6.6, title, 6.0)
    arrow((66.0, middle + 6.6), (68.4, middle + 6.6))
    ax.add_patch(FancyBboxPatch((60.4, middle - 6.4), 13.6, 6.4, boxstyle="round,pad=0,rounding_size=0.8", facecolor="white", edgecolor="black", linewidth=0.6))
    for k, (width, colour) in enumerate(((11.0, BLUE), (7.2, "#7fb4ee"), (4.6, "#b9c1c9"))):
        ax.add_patch(Rectangle((61.6, middle - 1.9 - 1.7 * k), width, 1.0, facecolor=colour, linewidth=0))
    arrow((72.6, middle + 4.4), (71.0, middle + 0.0), connectionstyle="arc3,rad=-0.25")
    arrow((63.4, middle + 0.0), (61.8, middle + 4.4), connectionstyle="arc3,rad=-0.25")
    write(67.2, middle + 1.9, "scores", 5.8, color=SOFT_TEXT)
    write(67.2, middle - 9.2, "list of all places, sorted:\ngo deeper or go back", 6.0, color=SOFT_TEXT)

    # Check
    box(81.0, 11, "Check")
    write(86.5, middle + 7.6, "the 6 best\nplaces again")
    for k in range(6):
        ax.add_patch(Rectangle((82.6 + (k % 3) * 2.75, middle + (0.6 if k < 3 else -2.4)), 2.3, 2.3, facecolor="#cfe8cf" if k == 0 else "#dfe4ea",
                               edgecolor=EVIDENCE if k == 0 else "#5c6670", linewidth=1.2 if k == 0 else 0.4))
    write(86.5, middle - 8.6, "8 frames\neach", 6.0, color=SOFT_TEXT)

    # Output
    box(95.0, 14.6, "Output", edge=INPUT, style="--")
    write(102.3, middle + 9.0, "answer", 6.0, color=SOFT_TEXT)
    write(102.3, middle + 5.6, "A  Disposable\nslippers", 6.4, fontweight="bold")
    write(102.3, middle + 1.0, "evidence", 6.0, color=SOFT_TEXT)
    picture(ax, frame(855.5), 97.0, middle - 6.4, 10.6, edge=EVIDENCE, line=1.6)
    write(102.3, middle - 8.8, "14:12 – 14:17", 6.3, color=EVIDENCE)

    for a, b in ((19.4, 22.4), (36.4, 39.4), (53.4, 56.4), (78.0, 81.0), (92.0, 95.0)):
        arrow((a, middle), (b, middle))

    # One frozen model does all looks; below it the share of the images
    ax.add_patch(FancyBboxPatch((22.4, 5.7), 69.6, 3.2, boxstyle="round,pad=0,rounding_size=0.9", facecolor="#ecc9c7", edgecolor="black", linewidth=0.6))
    write(57.2, 7.25, "one frozen vision-language model answers every look with probabilities (no training)", 6.5)
    for x in (29.4, 46.4, 67.2, 86.5):
        ax.plot([x, x], [8.9, low], color="black", linewidth=0.7, linestyle=(0, (1.5, 1.2)))
    place = 22.4
    for images, colour in ((32, "#fbe08a"), (144, "#b9c1c9"), (96, LIGHT_BLUE), (48, "#cfe8cf")):
        width = 69.6 * images / 320
        ax.add_patch(Rectangle((place, 1.0), width, 2.6, facecolor=colour, edgecolor="white", linewidth=1.0))
        write(place + width / 2, 2.2, str(images), 6.3)
        place += width
    ax.text(21.4, 2.2, "images per question", ha="right", va="center", fontsize=6.3, color=SOFT_TEXT)
    ax.text(93.0, 2.2, "= 320", ha="left", va="center", fontsize=6.3, color=SOFT_TEXT)
    save(fig, "fig_overview")


# -------------------------------------------------------------------------------------------------------- results

def by_step(data: dict) -> dict:
    """The answers after every step of the agent, on all questions of a run."""
    c, result = parameters(), {step: {} for step in STEPS}
    for q, record in data["search"].items():
        steps = {}
        if q in data["records"]:
            relation = choose_strategy(data["samples"][q].question, c["why"], c["use_during"], c["overview"])[0]
            steps = stages(data["records"][q], relation, data["lengths"][q])
        for step in STEPS:
            result[step][q] = {**record, **steps.get(step, {})}
    return result


def draw_results(everything: bool = False) -> None:
    """(a) Acc@GQA of the two baselines and the agent on every dataset. The exact values are in the main table. (b) What every step of the agent adds on 30 minutes with the 7B.

    With everything=True, unfinished runs are filled with a finished one. This only tests whether the final figure has enough space.
    """
    pale, grey, steps_colours = "#f9b08d", "#c3c9d0", ("#cfe2f8", "#7fb4ee", BLUE)
    line = {"edgecolor": "black", "linewidth": 0.5}
    runs = {m: [(n, d) for n in DATASETS if (d := load(m, n)) and len(d["single"]) >= d["size"]] for m in MODELS}
    if everything:
        runs = {m: [(n, load("35b", "lvbench30")) for n in DATASETS] for m in MODELS}
    fig = plt.figure(figsize=(WIDTH, 2.05))
    left, start, width = 0.068, 0.745, 0.25
    one = (start - 0.075 - left - 0.015) / sum(len(r) for r in runs.values())  # the same width for every dataset
    short = {"nextgqa": "NExT", "deveqa": "DeVE", "lvbench": "LVB\n5 min", "lvbench15": "LVB\n15 min", "lvbench30": "LVB\n30 min"}
    small = one < 0.08
    for model in MODELS:
        ax = fig.add_axes([left, 0.17, one * len(runs[model]), 0.62])
        for i, (name, data) in enumerate(runs[model]):
            for x, run, colour in ((i - 0.27, data["single"], pale), (i, data["even"], grey), (i + 0.27, data["search"], BLUE)):
                if run:  # the evenly spread looks of one dataset can still be running
                    ax.bar(x, share(run), 0.27, color=colour, **line)
        ax.set_xlim(-0.55, len(runs[model]) - 0.45)
        ax.set_xticks(range(len(runs[model])))
        ax.set_xticklabels([short[n] + ("" if d["complete"] else "\u2020") for n, d in runs[model]], fontsize=6 if small else 6.6)
        ax.set_ylim(0, 55)
        ax.set_yticks([0, 20, 40])
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"(a) {MODELS[model]}" if model == "7b" else MODELS[model], pad=4, fontsize=7.8)
        if model == "7b":
            ax.set_ylabel("Acc@GQA (%)", labelpad=2)
        else:
            ax.set_yticklabels([])
        left += one * len(runs[model]) + 0.015
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, **line) for c in (pale, grey, BLUE)]
    fig.legend(handles, ["single pass", "evenly spread looks", "search agent"], frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.37, 1.03), fontsize=7.2, handlelength=1.1)

    ax = fig.add_axes([start, 0.17, width, 0.62])
    data = load("7b", "lvbench30")
    steps = by_step(data)
    values = [share(data["single"]), *(share(steps[s]) for s in STEPS)]
    for i, (value, colour) in enumerate(zip(values, (pale, *steps_colours))):
        before = values[i - 1] if i else 0
        ax.bar(i, abs(value - before), 0.64, bottom=min(before, value), color=colour, **line)
        ax.text(i, max(before, value) + 0.3, f"{value - before:+.1f}" if i else f"{value:.1f}", ha="center", va="bottom", fontsize=6.6)
        if i < 3:
            ax.plot([i + 0.32, i + 0.68], [value, value], color="black", linewidth=0.6, linestyle=(0, (2, 1.5)))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["single", "scan", "search", "check"], fontsize=6.4)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 17)
    ax.set_yticks([0, 5, 10, 15])
    ax.grid(axis="y")
    ax.set_title("(b) Steps, 7B, 30 min" + ("" if data["complete"] else "\u2020"), pad=4, fontsize=7.8)
    if everything:
        save(fig, "test_full", Path("../alt"))
        return
    save(fig, "fig_results")
    for model in MODELS:
        for name in DATASETS:
            data = load(model, name)
            if data is None or not data["complete"]:
                print("  not finished:", model, name, len(data["single"]) if data else 0)


FIGURES = {"zoom": draw_zoom, "overview": draw_overview, "results": draw_results}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
