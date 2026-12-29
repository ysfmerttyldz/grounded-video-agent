"""LVBench: questions about 5-minute parts of long videos, with the time of the evidence (extra test on longer videos).

Wang et al., "LVBench: An Extreme Long Video Understanding Benchmark", https://huggingface.co/datasets/THUDM/LVBench.
The videos last 30 minutes and more. For every question we cut a part of 5 minutes at a random place that contains the
evidence. The rule was fixed on 28 December, before any run on this dataset. Importing this file
registers the dataset as "lvbench". It is not in src/data for the same reason as src/deveqa.py.
"lvbench15" and "lvbench30" have the same questions with parts of 15 and 30 minutes, so that only the length changes.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from src.config import ROOT
from src.data.samples import LOADERS, Sample

PART_SECONDS = 300
LONGER = {"lvbench15": 900, "lvbench30": 1800}
MIN_EVIDENCE = 5                        # seconds: at least as long as the moment that the agent returns
MAX_EVIDENCE = 0.25 * PART_SECONDS      # at most a quarter of the video, as for DeVE-QA
QUESTIONS = 200
MAX_BYTES = 10e9                        # size of the download
SEED = 42
CHOSEN = ROOT / "configs" / "lvbench_videos.json"   # {video: [archive, size in bytes]}

# These questions need the whole video or name a time in it, so they make no sense for a part of the video.
OTHER_TYPES = {"temporal grounding", "summarization"}
WHOLE_VIDEO = re.compile(r"\d:\d\d|\b(minutes?|seconds?|opening|ending|beginning|begins?|starts? of|end of|at the (start|end)|first|last|"
                         r"final(ly)?|whole|entire|throughout|total|overall|how many times|main(ly)?|video about)\b", re.IGNORECASE)


def seconds(text: str) -> float:
    """"01:02:03" or "02:03" in seconds."""
    return sum(float(x) * 60 ** i for i, x in enumerate(reversed(text.split(":"))))


def suitable_questions(root: Path, length: int = PART_SECONDS) -> list[tuple[Sample, float]]:
    """Questions that follow the rule, each with the second at which its part of the given length starts in the long video."""
    folder = "lvbench" if length == PART_SECONDS else f"lvbench{length // 60}"
    out = []
    for line in (root / "lvbench" / "video_info.meta.jsonl").read_text(encoding="utf-8").splitlines():
        video = json.loads(line)
        for q in video["qa"]:
            question, *options = re.split(r"\n\([A-D]\)\s*", q["question"].strip())
            times = q["time_reference"].split("-")
            if not re.fullmatch(r"[\d:]+-[\d:]+", q["time_reference"]) or len(options) != 4 or OTHER_TYPES & set(q["question_type"]) or WHOLE_VIDEO.search(question):
                continue
            start, end = seconds(times[0]), seconds(times[1])
            if not MIN_EVIDENCE <= end - start <= MAX_EVIDENCE:
                continue
            qid = f"{video['key']}_{q['uid']}"
            latest = min(start, 60 * video["video_info"]["duration_minutes"] - length)
            part = round(random.Random(f"{SEED}_{qid}").uniform(max(0, end - length), latest), 2)
            out.append((Sample(qid, video["key"], root / "videos" / folder / f"{qid}.mp4", question.strip().rstrip("?"),
                               [o.strip() for o in options], "ABCD".index(q["answer"]), "long",
                               [[round(start - part, 2), round(end - part, 2)]]), part))
    return sorted(out, key=lambda pair: pair[0].qid)


def choose_videos(questions: list[tuple[Sample, float]], sizes: dict[str, int]) -> list[str]:
    """The smallest files first, with all of their questions, until there are enough questions or the download is full."""
    count: dict[str, int] = {}
    for s, _ in questions:
        count[s.video_id] = count.get(s.video_id, 0) + 1
    chosen, total, size = [], 0, 0
    for v in sorted(count, key=lambda v: (sizes[v], v)):
        if total >= QUESTIONS or size + sizes[v] > MAX_BYTES:
            break
        chosen.append(v)
        total, size = total + count[v], size + sizes[v]
    return chosen


def chosen_questions(root: Path, length: int = PART_SECONDS) -> list[tuple[Sample, float]]:
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8"))
    return [(s, part) for s, part in suitable_questions(root, length) if s.video_id in chosen]


def load_lvbench(root: Path, split: str = "test") -> list[Sample]:
    """All suitable questions of the videos in CHOSEN; `split` is ignored."""
    return [s for s, _ in chosen_questions(root)]


LOADERS["lvbench"] = load_lvbench
for _name, _length in LONGER.items():
    LOADERS[_name] = lambda root, split="test", length=_length: [s for s, _ in chosen_questions(root, length)]
