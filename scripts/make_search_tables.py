"""Write the tables of the search agent and the numbers of the report text. No GPU is needed.

    python scripts/make_search_tables.py

report/tables/tab_search.tex        single pass, evenly spread looks and search agent, for both models and all datasets
report/tables/tab_search_ablation.tex   the agent after each step and evenly spread looks, with their images
report/tables/tab_search_cost.tex   images, calls, tokens and time of one question, and what the API runs really cost
report/tables/tab_search_gains.tex  all differences with their intervals, for the supplement
report/tables/numbers.tex           one LaTeX command per number, for example \\GainSevenDeve, so no result is typed by hand

A run that is not finished yet is left out, and its cells show a dash. Only the even looks of the 7B on NExT-GQA were not completed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from make_search_figures import by_step  # noqa: E402
from make_tables import write  # noqa: E402
from src.eval import analysis  # noqa: E402
from src.eval.search_runs import DATASETS, MODELS, RAW, even_with_check, gain, load, parts, rows, share  # noqa: E402

WORDS = {"7b": "Seven", "35b": "Large", "nextgqa": "Next", "deveqa": "Deve", "lvbench": "Five", "lvbench15": "Fifteen", "lvbench30": "Thirty"}
SMALL = r"{\scriptsize "  # only the table uses small letters for the intervals
OPEN = "--"  # a cell whose run was not completed
ENOUGH = 1.0  # a run is shown when all its questions are answered, because interim results still change a lot


def text(value: tuple[float, float, float]) -> str:
    mean, low, high = value
    return rf"${mean:+.1f}$ {{\scriptsize $[{low:+.1f}, {high:+.1f}]$}}"


def short_gain(value: tuple[float, float, float]) -> str:
    """A difference with its interval in small letters for the main table, bold if the whole interval is above zero."""
    mean, low, high = value
    return rf"{{\scriptsize ${f'{mean:+.1f}' if low <= 0 else rf'\mathbf{{{mean:+.1f}}}'}\,[{low:.1f}, {high:.1f}]$}}"


def pair(numbers: list) -> list[str]:
    """The numbers of one metric, the highest one bold, a dash for a run that was not completed."""
    shown = [None if n is None else f"{n:.1f}" for n in numbers]
    best = max((float(s) for s in shown if s), default=None)
    return [OPEN if s is None else rf"\textbf{{{s}}}" if float(s) == best else s for s in shown]


def error_kinds(data: dict) -> dict:
    """How many questions of the agent end in each kind of result. The evidence is seen if the middle of a look below ten seconds lies inside it."""
    kinds = dict.fromkeys(("Success", "NoSearch", "Unseen", "SeenWrong", "SeenElsewhere"), 0)
    good = analysis.values(data["search"])
    for q, r in data["search"].items():
        looks = data["records"][q]["trace"] if q in data["records"] else []
        if good[q]:
            kinds["Success"] += 1
        elif not looks:
            kinds["NoSearch"] += 1
        elif not any(s <= p["time"] <= e for s, e in r["segments"] for p in looks if p["length"] < 10):
            kinds["Unseen"] += 1
        else:
            kinds["SeenElsewhere" if r["prediction"] == r["answer"] else "SeenWrong"] += 1
    return kinds


def main_table(numbers: dict) -> None:
    """Methods in rows and datasets in columns, as in most papers. The differences of the agent to both baselines stand below each model."""
    short = {name: label.replace("LVBench, ", "") for name, label in DATASETS.items()}
    lines = [r"& & & & & & & \multicolumn{9}{c}{LVBench} \\", r"\cmidrule(l){8-16}",
             "& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{short[n]}}}" for n in DATASETS) + r" \\",
             "".join(rf"\cmidrule({'l' if c == 14 else 'lr'}){{{c}-{c + 2}}}" for c in range(2, 17, 3)),
             ["Method", *["Acc", "A@G", "A@U"] * len(DATASETS)], r"\midrule"]
    unfinished = []
    for model, title in MODELS.items():
        cells = {row: [] for row in ("Single pass", "Even looks", "Agent (ours)", "to single", "to even")}
        for name, label in DATASETS.items():
            data = load(model, name)
            if data is None or len(data["single"]) < ENOUGH * data["size"]:
                for row in ("Single pass", "Even looks", "Agent (ours)"):
                    cells[row] += [OPEN] * 3
                cells["to single"].append(OPEN)
                cells["to even"].append(OPEN)
                continue
            single, search, even = data["single"], data["search"], data["even"]
            if not data["complete"]:
                unfinished.append(f"{len(single):,} of {data['size']:,} questions ({label}, {model.upper()})")
            runs = [single, even or None, search]
            for metric in ("Acc", "Acc@GQA", "Acc@GQA_IoU"):
                for row, value in zip(cells, pair([share(r, metric) if r else None for r in runs])):
                    cells[row].append(value)
            difference = gain(data, search, single)
            cells["to single"].append(short_gain(difference))
            cells["to even"].append(short_gain(gain(data, search, even)) if even else OPEN)
            key = WORDS[model] + WORDS[name]
            numbers |= {f"N{key}": f"{len(single):,}", f"Single{key}": f"{share(single):.1f}", f"Agent{key}": f"{share(search):.1f}",
                        f"AccSingle{key}": f"{share(single, 'Acc'):.1f}", f"AccAgent{key}": f"{share(search, 'Acc'):.1f}",
                        f"Gain{key}": text(difference), f"GainShort{key}": f"{difference[0]:.1f}",
                        f"AccGain{key}": text(gain(data, search, single, "Acc")), f"IouGain{key}": text(gain(data, search, single, "Acc@GQA_IoU"))}
            for word, run in (("Single", single), ("Agent", search)):
                numbers[f"Count{word}{key}"] = str(round(share(run) * len(run) / 100))
            steps = by_step(data)
            numbers |= {f"StepSearch{key}": text(gain(data, steps["search"], steps["scan"])), f"StepCheck{key}": text(gain(data, steps["check"], steps["search"])),
                        f"ScanOnly{key}": f"{share(steps['scan']):.1f}"}
            if even:
                inside = [any(s <= p["time"] <= e for s, e in search[q]["segments"] for p in r["trace"] if p["length"] < 10) for q, r in data["records"].items()]
                found = [analysis.values({q: search[q]})[q] for q, near in zip(data["records"], inside) if near]
                numbers |= {f"Even{key}": f"{share(even):.1f}", f"Choice{key}": text(gain(data, search, even)), f"EvenGain{key}": text(gain(data, even, single)),
                            f"Inside{key}": f"{100 * np.mean(inside):.0f}", f"Found{key}": f"{np.mean(found):.0f}"}
                kinds = error_kinds(data)
                kinds["SeenFail"] = kinds["SeenWrong"] + kinds["SeenElsewhere"]
                numbers |= {f"{kind}{key}": str(n) for kind, n in kinds.items()}
        lines += [rf"\rowcolor{{band}}\multicolumn{{16}}{{c}}{{\textit{{{title}}}}} \\"]
        for row in ("Single pass", "Even looks", "Agent (ours)"):
            lines.append((r"\rowcolor{ours}" if row.startswith("Agent") else "") + " & ".join([row, *cells[row]]) + r" \\")
        for row, label in (("to single", r"vs.\ single pass"), ("to even", r"vs.\ even looks")):
            lines.append(" & ".join([label, *(rf"\multicolumn{{3}}{{c}}{{{c}}}" for c in cells[row])]) + r" \\")
    write("search", "l" + "c" * 15, lines, edge="")
    numbers["Unfinished"] = r" A dash marks a run that we did not complete because of its computational cost." if any(f" {OPEN} " in line or f"{{{OPEN}}}" in line for line in lines if isinstance(line, str)) else ""


def pooled(numbers: dict) -> None:
    """Search against evenly spread looks over all runs on the long videos together. The videos are drawn, so the runs on one video stay together."""
    ours, others, videos, unchecked = {}, {}, {}, {}  # unchecked: the agent before its check, a step that the even looks do not have
    for model in MODELS:
        for name in ("lvbench15", "lvbench30"):
            data = load(model, name)
            if data is None or len(data["single"]) < ENOUGH * data["size"]:
                continue
            search, even = analysis.values(data["search"]), analysis.values(data["even"])
            ours |= {(model, name, q): v for q, v in search.items()}
            unchecked |= {(model, name, q): v for q, v in analysis.values(by_step(data)["search"]).items()}
            others |= {(model, name, q): v for q, v in even.items()}
            videos |= {(model, name, q): data["videos"][q] for q in search}
    for key, run in (("ChoiceAll", ours), ("ChoiceNoCheck", unchecked)):
        mean, drawn = analysis.bootstrap(run, others, videos)
        numbers[key] = text((mean, *np.percentile(drawn, [2.5, 97.5])))
    numbers["NChoiceAll"] = f"{len(ours):,}"
    # the comparison that was fixed before its run: the even looks with the same check as the agent, both with 320 images
    checked = {(m, n): even_with_check(m, n, load(m, n)) for m in MODELS for n in ("lvbench15", "lvbench30")}
    if all(checked.values()):
        others = {(m, n, q): v for (m, n), run in checked.items() for q, v in analysis.values(run).items()}
        mean, drawn = analysis.bootstrap(ours, others, videos)
        numbers["ChoiceSameCheck"] = text((mean, *np.percentile(drawn, [2.5, 97.5])))


def controls(numbers: dict) -> None:
    """Checks of the evaluation: the segments of the single pass as the model wrote them, always the middle, and both models on the same questions."""
    for model in MODELS:
        for name in DATASETS:
            data = load(model, name)
            if data is None or len(data["single"]) < ENOUGH * data["size"]:
                continue
            key, search = WORDS[model] + WORDS[name], data["search"]
            middle = {q: {**r, "pred_segment": [data["lengths"][q] / 2 - 2.5, data["lengths"][q] / 2 + 2.5]} for q, r in search.items()}
            numbers |= {f"OwnGain{key}": text(gain(data, search, data["own"])), f"OwnIouGain{key}": text(gain(data, search, data["own"], "Acc@GQA_IoU")),
                        f"Middle{key}": f"{share(middle):.1f}"}
    for name in DATASETS:  # gain of the small model minus gain of the large one
        small, large = load("7b", name), load("35b", name)
        if small is None or large is None:
            continue
        each = []
        for data in (small, large):
            search, single = analysis.values(data["search"]), analysis.values(data["single"])
            each.append({q: search[q] - single[q] for q in search if q in small["single"] and q in large["single"]})
        mean, drawn = analysis.bootstrap(*each, {q: small["videos"][q] for q in each[0]})
        numbers[f"Gap{WORDS[name]}"] = text((mean, *np.percentile(drawn, [2.5, 97.5])))


def gains_table(numbers: dict) -> None:
    """All differences with their intervals, for the supplement."""
    lines = [r" & & & \multicolumn{3}{c}{Agent $-$ single pass} & \multicolumn{2}{c}{Difference to even looks (A@G)} \\", r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
             ["Model", "Dataset", "Questions", "Acc", "A@G", "A@U", "Agent", "Agent without check"], r"\midrule"]
    interim = False
    for model, title in MODELS.items():
        for name, label in DATASETS.items():
            data = load(model, name)
            if data is None or len(data["single"]) < ENOUGH * data["size"]:
                continue
            interim |= not data["complete"]
            cells = [title, label, f"{len(data['single']):,}" + ("" if data["complete"] else r"$^\dagger$")]
            cells += [text(gain(data, data["search"], data["single"], metric)) for metric in ("Acc", "Acc@GQA", "Acc@GQA_IoU")]
            cells += [text(gain(data, run, data["even"])) if data["even"] else OPEN for run in (data["search"], by_step(data)["search"])]
            lines.append(cells)
    write("search_gains", "llrrrrrr", lines)
    numbers["GainNote"] = r" $^\dagger$ Run not finished, interim result." if interim else r" A dash marks a run that we did not complete." if any(OPEN in line for line in lines if isinstance(line, list)) else ""


def same_check_table() -> None:
    """The agent against 32 even looks with the same check, for the supplement."""
    lines = [["Model", "Dataset", "Even looks with check", "Agent", "A@G", "Acc", "A@U"], r"\midrule"]
    for model, title in MODELS.items():
        for name in ("lvbench15", "lvbench30"):
            data = load(model, name)
            checked = even_with_check(model, name, data)
            if checked:
                lines.append([title, DATASETS[name], f"{share(checked):.1f}", f"{share(data['search']):.1f}",
                              *(text(gain(data, data["search"], checked, m)) for m in ("Acc@GQA", "Acc", "Acc@GQA_IoU"))])
    write("search_same_check", "llrrrrr", lines)


def ablation_table() -> None:
    """The agent stopped after each step, next to the single pass and to evenly spread looks, with the images each of them needs."""
    groups = [(m, n, d) for m in MODELS for n in ("lvbench15", "lvbench30") if (d := load(m, n)) and len(d["single"]) >= ENOUGH * d["size"]]
    star = lambda d: "" if d["complete"] else r"$^\dagger$"  # noqa: E731
    models = [m for m in MODELS if any(g[0] == m for g in groups)]
    head, rule, column = [], [], 3
    for m in models:
        size = sum(g[0] == m for g in groups)
        head.append(rf"\multicolumn{{{size}}}{{c}}{{{m.upper()}}}")
        rule.append(rf"\cmidrule(lr){{{column}-{column + size - 1}}}")
        column += size
    lines = [" & & " + " & ".join(head) + r" \\", "".join(rule), ["Minutes", "Images", *(f"{n[7:]}{star(d)}" for _, n, d in groups)], r"\midrule"]
    # 32 images of the global view, 48 parts, 32 looks or 47 borders with 3 images each, 6 checked places with 8 images each
    variants = (("Single pass", 32, "single"), ("Even looks", 32 + 144 + 141, "even"),
                (r"\ \ with check", 32 + 144 + 96 + 48, "even_check"), ("Scan", 32 + 144, "scan"),
                (r"\ \ + search", 32 + 144 + 96, "search"), (r"\ \ + check (ours)", 32 + 144 + 96 + 48, "check"))
    results = [{"single": d["single"], "even": d["even"], "even_check": even_with_check(m, n, d), **by_step(d)} for m, n, d in groups]
    variants = [v for v in variants if all(run[v[2]] for run in results)]
    shares = [[share(run[key]) for run in results] for _, _, key in variants]
    best = [max(row[i] for row in shares) for i in range(len(groups))]
    for (label, images, _), row in zip(variants, shares):
        if label == "Scan":
            lines.append(r"\midrule")
        cells = [label, str(images), *(rf"\textbf{{{v:.1f}}}" if v == best[i] else f"{v:.1f}" for i, v in enumerate(row))]
        lines.append((r"\rowcolor{ours}" if "ours" in label else "") + " & ".join(cells) + r" \\")
    write("search_ablation", "lr" + "r" * len(groups), lines, edge="")


def api_price(name: str) -> tuple[float, float]:
    """Dollars for 1,000 questions with Qwen4-35B: single pass and search agent, from the bills in results/raw/api_billing.json."""
    bill = json.loads((RAW / "api_billing.json").read_text(encoding="utf-8"))
    tokens = lambda r: (r["input_tokens"] * bill["input_per_mtok"] + r["output_tokens"] * bill["output_per_mtok"]) / 1000  # noqa: E731
    single = float(np.mean([tokens(r) for r in rows(parts(name, "baseline")).values()]))
    each = lambda part: 1000 * part["dollars"] / part["questions"]  # noqa: E731
    if name != "lvbench15":
        return single, each(bill[name]["first"]) + each(bill[name]["search"])
    known = {q: sum(s["step"] == "clip" for s in r["trace"]) for q, r in rows(parts(name, "adaptive", "traces")).items()}
    records = load("35b", name)["records"]  # only questions with a search
    search = sum(3 * (len(r["trace"]) - known[q]) + 48 for q, r in records.items())
    even = 3 * 47 * len(records)
    first = float(np.mean([tokens(r) for r in rows(parts(name, "adaptive")).values()]))
    return single, first + each(bill[name]["search_and_even"]) * search / (search + even)


def cost_table(numbers: dict) -> None:
    """Measured cost of one question: computing time of the local model on 30 minutes and price of the model over the API."""
    keys = ("images", "calls", "input_tokens", "model_seconds")
    kept = rows([RAW / "single_7b_lvbench30.jsonl"])
    extra = {q: r["usage"] for q, r in rows(sorted(RAW.glob("long_search_7b_l4_w*.jsonl"))).items() if q in kept}
    single = [float(np.mean([kept[q]["single"][k] for q in extra])) for k in keys]
    agent = [float(np.mean([kept[q]["first"][k] + extra[q][k] for q in extra])) for k in keys]
    prices = [api_price(name) for name in ("nextgqa", "deveqa", "lvbench15")]
    lines = [["", "Single", "Agent", "Factor"], r"\midrule", r"\rowcolor{band}\multicolumn{4}{c}{\textit{7B, local, one question of 30 min}} \\"]
    for label, a, b, digits in (("Images", single[0], agent[0], 0), ("Tokens (thousand)", single[2] / 1000, agent[2] / 1000, 1), ("Time (s)", single[3], agent[3], 0)):
        lines.append([label, f"{a:.{digits}f}", f"{b:.{digits}f}", rf"{b / a:.0f}$\times$"])
    lines.append(r"\rowcolor{band}\multicolumn{4}{c}{\textit{35B, API, \$ for 1,000 questions}} \\")
    for label, (a, b) in zip(("NExT-GQA", "DeVE-QA", "LVBench, 15 min"), prices):
        lines.append([label, f"{a:.2f}", f"{b:.2f}", rf"{b / a:.0f}$\times$"])
    write("search_cost", "lrrr", lines, edge="")
    print("time and tokens from", len(extra), "questions")


def main() -> None:
    numbers: dict[str, str] = {}
    main_table(numbers)
    pooled(numbers)
    controls(numbers)
    gains_table(numbers)
    ablation_table()
    same_check_table()
    cost_table(numbers)
    # A number of a run that does not exist yet is shown as "[running]" in the text
    names = {k[: -len(end)] for end in ("SevenThirty", "LargeThirty") for k in numbers if k.endswith(end)}
    open_runs = [(m, d) for m in MODELS for d in DATASETS if not ((run := load(m, d)) and run["complete"])]
    for m in MODELS:
        for d in DATASETS:
            for name in names:
                numbers.setdefault(name + WORDS[m] + WORDS[d], r"\emph{[running]}")
    long_runs = [d for m in MODELS for n in ("lvbench15", "lvbench30") if (d := load(m, n)) and len(d["single"]) >= ENOUGH * d["size"]]
    numbers["LongNote"] = "" if all(d["complete"] for d in long_runs) else r" $^\dagger$ Run not finished, interim result."
    numbers["StarNote"] = " Runs that are not finished are left out." if open_runs else ""
    numbers["RunNote"] = r" $^\dagger$ Run not finished, interim result." if open_runs else ""
    out = ROOT / "report" / "tables" / "numbers.tex"
    out.write_text("% Written by scripts/make_search_tables.py\n" + "".join(rf"\newcommand{{\{k}}}{{{v.replace(SMALL, chr(123))}}}" + "\n" for k, v in numbers.items()), encoding="utf-8", newline="\n")
    print("written:", out)


if __name__ == "__main__":
    main()
