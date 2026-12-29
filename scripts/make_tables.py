"""Write the tables of the report from the stored predictions. No GPU is needed.

    python scripts/make_tables.py            all tables
    python scripts/make_tables.py main cost  only these

Every number is computed from results/raw/runs, with the same data as the figures (src/eval/report.py). The files go to
report/tables/tab_*.tex and contain only the tabular part; the captions are in report/assets.tex. Best values are bold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.eval import analysis  # noqa: E402
from src.eval.metrics import estimate_cost  # noqa: E402
from src.eval.report import DATASETS, FILES, load_dataset, same_budget  # noqa: E402

OUT = Path("report/tables")
COST = Path("results/raw/cost_l4")
FIXED = "Single pass, 96 frames"
AGENT, BASE, WHOLE, FULL = "Adaptive agent", "Single pass, 32 frames", "Single pass, whole video", "Full search"


def write(name: str, columns: str, rows: list, edge: str = "@{}") -> None:
    """rows: a list of cells is one row, a string is written as it is (for example a line)."""
    lines = [r"\begin{tabular}{" + edge + columns + edge + "}", r"\toprule"]
    for row in rows:
        lines.append(row if isinstance(row, str) else " & ".join(str(cell) for cell in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("written:", OUT / f"tab_{name}.tex")


def bold_best(numbers: list[float], digits: int = 1) -> list[str]:
    """The numbers as text, the highest one in bold."""
    text = [f"{x:.{digits}f}" for x in numbers]
    best = f"{max(numbers):.{digits}f}"
    return [rf"\textbf{{{t}}}" if t == best else t for t in text]


def gain(ours: dict, others: dict, videos: dict | None) -> str:
    """Paired difference in Acc@GQA with its 95 % interval, with real minus signs."""
    return interval(*analysis.bootstrap(analysis.values(ours), analysis.values(others), videos))


def interval(mean: float, drawn: np.ndarray) -> str:
    low, high = np.percentile(drawn, [2.5, 97.5])
    return rf"${mean:+.1f}$ {{\scriptsize $[{low:+.1f}, {high:+.1f}]$}}"


def acc_gqa(run: dict) -> float:
    return analysis.summary(run)["Acc@GQA"]


def data_table() -> None:
    """The three datasets as we use them."""
    rows = [["Dataset", "Split", "Questions", "Videos", "Options", "Video (s)", "Evidence (s)", r"Evidence / video (\%)"], r"\midrule"]
    for name, key in DATASETS.items():
        data = load_dataset(name)
        videos = {data["videos"][q] if data["videos"] else q.rsplit("_", 1)[0] for q in data["scan"]}
        evidence = {q: sum(end - start for start, end in r["segments"]) for q, r in data["scan"].items()}
        options = {len(steps[0]["raw"].split(",")) for steps in data["scores"].values()}
        rows.append([name, key.split("_")[1], f"{len(data['scan']):,}", len(videos), "/".join(map(str, sorted(options))),
                     f"{np.median(list(data['lengths'].values())):.0f}", f"{np.median(list(evidence.values())):.1f}",
                     f"{100 * np.median([evidence[q] / data['lengths'][q] for q in evidence]):.0f}"])
    write("data", "llrrrrrr", rows)


def main_table() -> None:
    """Main comparison: all methods on all datasets."""
    data = {name: load_dataset(name) for name in DATASETS}
    metrics = ["Acc", "IoP@0.5", "Acc@GQA", "Acc@GQA_IoU"]
    rows = ["& " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{name}}}" for name in DATASETS) + r" \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}",
            ["Method"] + ["Acc", "IoP", r"\textbf{A@G}", "A@U"] * 3, r"\midrule"]
    columns = []
    for name in DATASETS:
        for metric in metrics:
            numbers = {m: analysis.summary(data[name]["runs"][m])[metric] for m in FILES if m in data[name]["runs"]}
            columns.append(dict(zip(numbers, bold_best(list(numbers.values())))))
    for method in FILES:
        rows.append([method] + [column.get(method, "--") for column in columns])
        if method == WHOLE or method == "Question only":
            rows.append(r"\midrule")
    rows += [r"\midrule", r"\multicolumn{13}{@{}l}{\textit{Adaptive agent minus the other method, Acc@GQA}} \\"]
    for other in (BASE, WHOLE, FULL):
        rows.append([other] + [rf"\multicolumn{{4}}{{c}}{{{gain(d['runs'][AGENT], d['runs'][other], d['videos'])}}}" for d in data.values()])
    write("main", "l" + r"*{12}{w{r}{1.95em}}", rows)


def groups_table(name: str, title: str, groups: dict[str, set]) -> None:
    """Acc@GQA of all methods on groups of NExT-GQA questions, and the gain of the agent in every group."""
    runs = load_dataset("NExT-GQA")["runs"]
    rows = [[title, "$n$", "32 fr.", "Whole", "Full", "Agent", "Agent $-$ 32 fr.", "Agent $-$ whole"], r"\midrule"]
    for group, qids in groups.items():
        if group == "All":
            rows.append(r"\midrule")
        part = {method: analysis.keep(runs[method], qids) for method in (BASE, WHOLE, FULL, AGENT)}
        rows.append([group, f"{len(qids):,}"] + bold_best([acc_gqa(run) for run in part.values()])
                    + [gain(part[AGENT], part[BASE], None), gain(part[AGENT], part[WHOLE], None)])
    write(name, "lrrrrrrr", rows)


def length_table() -> None:
    lengths = load_dataset("NExT-GQA")["lengths"]
    groups = {"$<$ 30\\,s": (0, 30), "30--60\\,s": (30, 60), "$\\geq$ 60\\,s": (60, np.inf), "All": (0, np.inf)}
    groups_table("length", "Video length", {g: {q for q, t in lengths.items() if low <= t < high} for g, (low, high) in groups.items()})


def type_table() -> None:
    scan = load_dataset("NExT-GQA")["scan"]
    names = {"Why": "CW", "How": "CH", "After an event": "TN", "During an event": "TC", "Before an event": "TP"}
    groups = {g: {q for q, r in scan.items() if r["qtype"] == code} for g, code in names.items()}
    groups_table("type", "Question type", groups | {"All": set(scan)})


def ablation_table() -> None:
    """(a) parts of the agent on all questions, (b) how the clips are chosen, where the budget is too small for all clips."""
    data = load_dataset("NExT-GQA")

    def agent(qids=None, **changes) -> dict:
        scan = analysis.keep(data["scan"], qids) if qids else data["scan"]
        return analysis.adaptive_from_scores(scan, data["scores"], data["settings"], **changes)

    rows = [["Variant", "Acc", "Acc@GQA", "Images", "Adaptive agent $-$ variant"], r"\midrule",
            rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{(a) Parts of the agent, all {len(data['scan']):,} questions}}}} \\"]
    ours = agent()
    for name, run in (("Adaptive agent", ours), ("without the event in the question", agent(use_event=False)),
                      ("without neighbouring clips", agent(smooth=0.0)), ("answer from the first look only", agent(clips_change_answer=False))):
        m = analysis.summary(run)
        rows.append([name, f"{m['Acc']:.1f}", f"{m['Acc@GQA']:.1f}", f"{m['avg_images']:.0f}", "--" if run is ours else gain(ours, run, None)])

    qids = analysis.over_budget(data["scores"])
    rows += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{(b) Choice of the clips, {len(qids)} questions with more clips than the budget allows}}}} \\"]
    reference = analysis.values(agent(qids))
    for name, variant in (("chosen from what was seen (ours)", "adaptive"), ("evenly spread", "uniform clips"), ("random", "random clips"),
                          ("our rule with shuffled scores", "shuffled scores"), ("all clips, no budget", "all clips")):
        seeds = 20 if variant in ("random clips", "shuffled scores") else 1
        runs = [agent(qids, variant=variant, seed=seed) for seed in range(seeds)]
        quality, right = analysis.average_values(runs), analysis.average_values(runs, "Acc")
        rows.append([name, f"{np.mean(list(right.values())):.1f}", f"{np.mean(list(quality.values())):.1f}", f"{analysis.summary(runs[0])['avg_images']:.0f}",
                     "--" if variant == "adaptive" else interval(*analysis.bootstrap(reference, quality))])
    write("ablation", "lrrrr", rows)
    # Short version for the report: without the images and without the least important rows
    left_out = ("without neighbouring clips", "answer from the first look only", "our rule with shuffled scores")
    write("ablation_short", "lrrr", [row.replace("{5}", "{4}") if isinstance(row, str) else row[:3] + row[4:] for row in rows if row[0] not in left_out])


def source_table() -> None:
    """Where the gain comes from, with about 96 images for every method."""
    runs = {name: same_budget(name) for name in DATASETS}

    def mixed(answers: dict, evidence: dict) -> dict:
        return {qid: {**record, "pred_segment": evidence[qid]["pred_segment"]} for qid, record in answers.items()}

    rows = [["Answer from", "Evidence from"] + [f"{name} ({len(r['single'])})" for name, r in runs.items()], r"\midrule"]
    for answers, evidence in (("single", "single"), ("adaptive", "single"), ("single", "adaptive"), ("adaptive", "adaptive")):
        names = {"single": "single pass", "adaptive": "adaptive agent"}
        rows.append([names[answers], names[evidence]] + [f"{acc_gqa(mixed(r[answers], r[evidence])):.1f}" for r in runs.values()])
    rows += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{Steps of the gain}} \\"]
    for name, ours, others in (("Look clip by clip, evenly spread", "even", "single"),
                               ("Choose the clips from what was seen", "adaptive", "even"), ("Both", "adaptive", "single")):
        rows.append([rf"\multicolumn{{2}}{{@{{}}l}}{{{name}}}"] + [gain(r[ours], r[others], load_dataset(d)["videos"]) for d, r in runs.items()])
    write("source", "llrrr", rows)


def cost_table() -> None:
    """Cost of one question, all measured on the same type of GPU (NVIDIA L4). Only live runs, because time cannot be
    computed from stored scores. For NExT-GQA, 100 questions were run again on this GPU (results/raw/cost_l4)."""
    prices = load_config()["cost"]
    rows = [["Dataset", "Method", "Images", "Calls", "Tokens (k)", "Time (s)", "95th", "GPU (GB)", r"\$ / 1,000"]]
    for name in DATASETS:
        rows.append(r"\midrule")
        live = load_dataset(name)["live"]
        if name == "NExT-GQA":
            files = {BASE: "baseline", WHOLE: "baseline_dense_1fps", FIXED: "baseline_uniform_96", FULL: "scan", AGENT: "adaptive"}
            live = {m: analysis.load_run(next(COST.glob(f"qwen_nextgqa_test_{file}_????????"))) for m, file in files.items()}
        for k, method in enumerate(m for m in (BASE, WHOLE, FIXED, FULL, AGENT) if m in live):
            m, records = analysis.summary(live[method]), list(live[method].values())
            rows.append([name if k == 0 else "", method, f"{m['avg_images']:.0f}", f"{m['avg_calls']:.0f}",
                         f"{(m['avg_input_tokens'] + m['avg_output_tokens']) / 1000:.1f}", f"{m['avg_total_seconds']:.1f}",
                         f"{np.percentile([r['total_seconds'] for r in records], 95):.1f}", f"{m['max_gpu_gb']:.1f}",
                         f"{1000 * estimate_cost(records, prices) / len(records):.2f}"])
    write("cost", "llrrrrrrr", rows)


def measure_table() -> None:
    """Does the result depend on the length of the segments or on the measure?"""
    rows = ["& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in DATASETS) + r" \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}", ["Method"] + ["5\\,s", "own", "IoU"] * 3, r"\midrule"]
    columns = []
    for name in DATASETS:
        data = load_dataset(name)
        for kind, metric in (("runs", "Acc@GQA"), ("own", "Acc@GQA"), ("own", "Acc@GQA_IoU")):
            columns.append(bold_best([analysis.summary(data[kind][m])[metric] for m in (BASE, WHOLE, FULL, AGENT)]))
    for k, method in enumerate((BASE, WHOLE, FULL, AGENT)):
        rows.append([method] + [column[k] for column in columns])
    write("measure", "l" + r"*{9}{w{r}{2.3em}}", rows)


def settings_table() -> None:
    """The settings of the adaptive agent, read from the configuration file."""
    config = load_config()
    s, a = config["scan"], config["adaptive"]
    rows = [["Setting", "Value", "Setting", "Value"], r"\midrule",
            ["Frames of the first look", s["glance_frames"], "Image budget", a["budget"]],
            ["Clip length", f"{s['clip_seconds']}\\,s, {s['clip_frames']} frames", "Clips before the agent chooses", a["clips"]],
            ["Clips per video", f"at most {s['max_clips']}", "Weight of the clip scores", s["evidence_weight"]],
            ["Returned evidence", f"{s['window_seconds']}\\,s", "Weight of neighbouring clips", a["smooth"]],
            ["Event to evidence, after/before", f"{s['horizon']}\\,s", "Event to evidence, during", f"{s['overlap']}\\,s"]]
    write("settings", "llll", rows)


def choice_table() -> None:
    """What the choice of the clips adds at 96 images. Numbers: scripts/choice_analysis.py."""
    stored = json.loads(Path("results/raw/choice_analysis.json").read_text(encoding="utf-8"))["rows"]

    def cell(d: dict) -> str:
        return rf"${d['difference']:+.1f}$ {{\scriptsize $[{d['low']:+.1f}, {d['high']:+.1f}]$}}"

    rows = [r"& & \multicolumn{2}{c}{Acc@GQA, agent minus} & \multicolumn{3}{c}{Clips inside the evidence (\%)} \\",
            r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
            ["Dataset", "$n$", "evenly spread", "random", "even", "agent", "difference"], r"\midrule"]
    for name in [*DATASETS, "All three"]:
        even, random = (next(r for r in stored if r["dataset"] == name and r["budget"] == 96 and r["other"] == other)
                        for other in ("uniform clips", "random clips"))
        clips = even["clips in the evidence"]
        if name == "All three":
            rows.append(r"\midrule")
            parts = [r for r in stored if r["dataset"] in DATASETS and r["budget"] == 96 and r["other"] == "uniform clips"]
            for key in ("uniform clips", "adaptive"):
                clips[key] = sum(r["n"] * r["clips in the evidence"][key] for r in parts) / even["n"]
        rows.append([name, f"{even['n']:,}", cell(even["Acc@GQA"]), cell(random["Acc@GQA"]), f"{clips['uniform clips']:.1f}",
                     f"{clips['adaptive']:.1f}", cell(clips)])
    write("choice", "lrrrrrr", rows)


def place_table() -> None:
    """Control: the answers of the agent with the same fixed evidence for every question."""
    rows = [["Evidence, with the answers of the agent", *DATASETS], r"\midrule"]
    data = {name: load_dataset(name) for name in DATASETS}

    def fixed(d: dict, place: float) -> dict:
        """Always the 5 seconds at the same relative place: 0 = start, 0.5 = middle, 1 = end of the video."""
        result = {}
        for qid, record in d["runs"][AGENT].items():
            start = place * max(d["lengths"][qid] - 5, 0)
            result[qid] = {**record, "pred_segment": [start, min(start + 5, d["lengths"][qid])]}
        return result

    columns = [bold_best([acc_gqa(run) for run in (fixed(d, 0), fixed(d, 0.5), fixed(d, 1), d["runs"][AGENT])]) for d in data.values()]
    for k, name in enumerate(("always the first 5 seconds", "always the middle", "always the last 5 seconds", "chosen by the agent")):
        rows.append([name] + [column[k] for column in columns])
    write("place", "lrrr", rows)


def budget_table() -> None:
    """Other budgets than 96 images. The numbers come from scripts/budget_curve.py."""
    data = json.loads(Path("results/raw/budget_curve.json").read_text(encoding="utf-8"))
    data = {name: data[name] for name in DATASETS}
    rows = [["Budget (images)"] + list(data), r"\midrule"]
    for budget in next(iter(data.values()))["budgets"]:
        cells = [d["budgets"][budget] for d in data.values()]
        rows.append([budget] + [f"{c['adaptive']['Acc@GQA']:.1f} / {c['uniform clips']['Acc@GQA']:.1f}" for c in cells])
    write("budget", "lrrr", rows)


def sensitivity_table() -> None:
    """Other values of the constants, on validation questions. The numbers come from scripts/sensitivity.py."""
    data = json.loads(Path("results/raw/sensitivity.json").read_text(encoding="utf-8"))
    names = {"kappa": "Weight of the exploration bonus", "start": "Share of the clips at the start", "smooth": "Weight of the neighbouring clips",
             "window": "Length of the segment (s)"}
    used = {"kappa": 0.15, "start": 0.5, "smooth": 0.25, "window": 5.0}
    rows = [["Constant", "Value", "Acc@GQA", "Difference"], r"\midrule"]
    for constant, name in names.items():
        for row in [r for r in data["values"] if r["constant"] == constant]:
            same = row["value"] == used[constant]
            rows.append([name if row is next(r for r in data["values"] if r["constant"] == constant) else "", f"{row['value']:g}" + (" (used)" if same else ""),
                         row["Acc@GQA"], "--" if same else f"${row['difference'].split(' ')[0]}$ $" + row["difference"].split(" ", 1)[1] + "$"])
    write("sensitivity", "lrrr", rows)


def segment_table() -> None:
    """Other lengths of the segment, and IoU instead of IoP. The numbers come from scripts/segment_length.py."""
    data = json.loads(Path("results/raw/segment_length.json").read_text(encoding="utf-8"))
    rows = [["", *(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in data)], ["Length"] + ["Agent", "$-$ 32 frames", "$-$ whole video"] * len(data)]
    for metric, title in (("Acc@GQA", r"Correct answer and IoP $\geq 0.5$"), ("Acc@GQA_IoU", r"Correct answer and IoU $\geq 0.3$")):
        rows += [r"\midrule", rf"\multicolumn{{{1 + 3 * len(data)}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for seconds in (2, 3, 5, 8, 10):
            row = [f"{seconds} s"]
            for result in data.values():
                values = result[f"{metric}, {seconds} s"]
                row += [values["Adaptive agent"], *(f"${values[k]}$".replace(" [", r"\ [") for k in ("agent - 32 frames", "agent - whole video"))]
            rows.append(row)
    write("segment", "l" + "rrr" * len(data), rows)


def second_look_table() -> None:
    """The full search with and without its second looks. The numbers come from scripts/second_look.py."""
    data = json.loads(Path("results/raw/second_look.json").read_text(encoding="utf-8"))
    data = {name: data[name] for name in DATASETS}
    rows = [["", *data], r"\midrule", ["Questions with a second look (\\%)"] + [d["with a second look (%)"] for d in data.values()]]
    for name, key in (("Full search", "Full search"), ("Full search without second looks", "without second looks"),
                      ("Rule of the agent, all clips", "agent rule, all clips")):
        rows.append([name] + [d[key]["Acc@GQA"] for d in data.values()])
    rows.append(["Difference due to the second looks"] + [f"${d['Full search - without second looks']['Acc@GQA']}$".replace(" [", r"\ [") for d in data.values()])
    write("second_look", "l" + "r" * len(data), rows)


def belief_table() -> None:
    """Other forms of the belief, on validation questions. The numbers come from scripts/belief_check.py."""
    data = json.loads(Path("results/raw/belief_check.json").read_text(encoding="utf-8"))["validation"]
    rows = [["Exponent of the evidence", "Clips", "Acc", "Acc@GQA"], r"\midrule"]
    for row in sorted(data, key=lambda r: (r["clips"], r["weight"])):
        same = row["weight"] == 0.5 and row["clips"] == 1
        rows.append([f"{row['weight']:g}" + (" (used)" if same else ""), "best" if row["clips"] == 1 else "mean of the best 3"]
                    + ["--" if same else f"${row[m + ', difference']}$".replace(" [", r"\ [") for m in ("Acc", "Acc@GQA")])
    write("belief", "llrr", rows)


def missing_table() -> None:
    """Replies of the single passes without a valid option. The numbers come from scripts/no_answer_check.py."""
    data = json.loads(Path("results/raw/no_answer_check.json").read_text(encoding="utf-8"))
    rows = [["", *DATASETS], r"\midrule"]
    for method, key in ((BASE, "32 frames"), (WHOLE, "whole video")):
        rows.append([method] + [f"{data[d]['missing'][key]} of {data[d]['questions']:,} ({100 * data[d]['missing'][key] / data[d]['questions']:.1f}\\%)" for d in DATASETS])
    write("missing", "lrrr", rows)


def fixed_table() -> None:
    """The agent with a fixed first answer. The numbers come from scripts/fixed_answer.py."""
    data = json.loads(Path("results/raw/fixed_answer.json").read_text(encoding="utf-8"))
    rows = [["", *data], r"\midrule"]
    for metric in ("Acc", "Acc@GQA"):
        for title, key in (("first answer fixed", "fixed"), ("agent", "agent"), ("difference", "agent - fixed")):
            cells = [d["fixed answer"][metric][key] for d in data.values()]
            rows.append([f"{metric}, {title}"] + [f"${c}$".replace(" [", r"\ [") if key == "agent - fixed" else c for c in cells])
    write("fixed", "lrrr", rows)


def equal_table() -> None:
    """The clips are chosen without the belief. The numbers come from scripts/fixed_answer.py."""
    data = {name: d["equal belief"] for name, d in json.loads(Path("results/raw/fixed_answer.json").read_text(encoding="utf-8")).items()}
    rows = [["", *data], r"\midrule", ["Questions"] + [d["questions"] for d in data.values()],
            ["Agent"] + [d["agent"] for d in data.values()], ["Equal belief in all options"] + [d["equal belief"] for d in data.values()],
            ["Difference"] + ["$" + d["agent - equal belief"].replace(" [", r"\ [") + "$" for d in data.values()]]
    write("equal", "lrrr", rows)


def borders_table() -> None:
    """Segments that grow over neighbouring clips. The numbers come from scripts/segment_borders.py."""
    data = json.loads(Path("results/raw/segment_borders.json").read_text(encoding="utf-8"))
    metrics = ["Acc@GQA", "Acc@GQA_IoU", "mIoU"]
    rows = ["& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in DATASETS) + r" \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
            ["Segments"] + ["A@G", "A@U", "mIoU"] * 3, r"\midrule"]
    for title, key in (("32 frames, 5 s", "32 frames, 5 seconds"), ("32 frames, 10 s", "32 frames, 10 seconds"), ("32 frames, as returned", "32 frames, own"),
                       ("Agent, 5 s (report)", "agent, 5 seconds"), ("Agent, 10 s", "agent, 10 seconds"), ("Agent, growing", "agent, borders")):
        rows.append([title] + [data[name][key][m] for name in DATASETS for m in metrics])
    write("borders", "l" + "rrr" * 3, rows)
    rows = [["Growing minus", "Metric", *DATASETS], r"\midrule"]
    for title, key in (("agent, 5 s", "borders - 5 seconds"), ("agent, 10 s", "borders - 10 seconds"), ("32 frames, as returned", "borders - 32 frames, own")):
        for i, (m, short) in enumerate(zip(metrics, ("A@G", "A@U", "mIoU"))):
            rows.append(["" if i else title, short] + ["$" + data[name][key][m].replace(" [", r"\ [") + "$" for name in DATASETS])
    write("borders_gap", "llrrr", rows)


TABLES = {"data": data_table, "main": main_table, "length": length_table, "type": type_table, "ablation": ablation_table, "source": source_table,
          "cost": cost_table, "measure": measure_table, "settings": settings_table, "choice": choice_table, "place": place_table, "budget": budget_table, "sensitivity": sensitivity_table,
          "segment": segment_table, "second_look": second_look_table, "belief": belief_table, "missing": missing_table, "fixed": fixed_table, "equal": equal_table, "borders": borders_table}

if __name__ == "__main__":
    for table in sys.argv[1:] or TABLES:
        TABLES[table]()
