"""DeVE-QA: questions about events in videos of a few minutes, with the time of the event (third dataset).

Questions: Qin et al., "Question-Answering Dense Video Events", SIGIR 2025, https://github.com/QHUni/DeVE-QA
Videos and their length: ActivityNet Captions.

This file is not in src/data because every file there is part of the run id (src/runner.py): adding one would
have changed the id of the final test while it was running. Importing it registers the dataset as "deveqa".
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.config import ROOT
from src.data.samples import LOADERS, Sample

# Fixed on 27 December, before any run on this dataset.
MIN_SECONDS = 120    # NExT-GQA has almost no videos of this length
MAX_SHARE = 0.25     # evidence at most a quarter of the video, otherwise a random moment is often right
SEED = 42
CHOSEN = ROOT / "configs" / "deveqa_questions.json"   # {question id: [offset, size] of its video in the archive}


def suitable_questions(root: Path) -> list[Sample]:
    """Test questions about videos of two minutes and more: one random question per video, options shuffled.

    The authors call the file "val"; it holds the test questions of their paper.
    """
    folder = root / "deveqa"
    seconds = {v["video_id"]: float(v["duration"]) for part in ("val1", "val2")
               for v in json.loads((folder / f"activitynet_captions_{part}.json").read_text(encoding="utf-8"))}
    by_video: dict[str, list[dict]] = {}
    for q in json.loads((folder / "DeVE-QA_val.json").read_text(encoding="utf-8")):
        start, end = q["timestamp"]
        length = seconds.get(q["vid"], 0)
        options = {o.strip().lower() for o in [q["answer"], *q["distract_answers"]]}
        if (length >= MIN_SECONDS and 0 < end - start <= MAX_SHARE * length
                and len(q["distract_answers"]) == 4 and len(options) == 5):  # some questions list a wrong option twice
            by_video.setdefault(q["vid"], []).append(q)
    out = []
    for vid, questions in sorted(by_video.items()):
        rng = random.Random(f"{SEED}_{vid}")
        q = rng.choice(sorted(questions, key=lambda x: x["qid"]))
        right = q["answer"].strip()
        options = [right, *(o.strip() for o in q["distract_answers"])]
        rng.shuffle(options)  # the file always names the right answer separately
        out.append(Sample(q["qid"], vid, root / "videos" / "deveqa" / f"{vid}.mp4", q["question"].strip().rstrip("?"),
                          options, options.index(right), "event", [[float(t) for t in q["timestamp"]]]))
    return sorted(out, key=lambda s: s.qid)


def choose(samples: list[Sample], available: set[str], n: int) -> list[Sample]:
    """n random questions; those whose video is not in the archive are replaced by the next random ones."""
    rng = random.Random(SEED)
    first = rng.sample(samples, n)
    rest = [s for s in samples if s not in first]
    rng.shuffle(rest)
    return [s for s in first + rest if s.video_id in available][:n]


def load_deveqa(root: Path, split: str = "test") -> list[Sample]:
    """The questions listed in CHOSEN; `split` is ignored."""
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8"))
    return [s for s in suitable_questions(root) if s.qid in chosen]


LOADERS["deveqa"] = load_deveqa
