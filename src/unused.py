"""Test questions of NExT-GQA that were not used in any experiment, for one confirmation run.

Rule: questions outside of the 1,500 of the main comparison, whose video has more clips than 96
images allow, and which the agents search clip by clip. All of them are used, so there is nothing to draw.
"""

from __future__ import annotations

from pathlib import Path

from src.agent.scan import clip_grid
from src.config import load_config
from src.data.samples import LOADERS, Sample, load_samples
from src.parsing import choose_strategy
from src.video.frames import Video

MAIN_COMPARISON = 1500  # questions, drawn with the seed of the configuration


def load_unused(root: Path, split: str = "test") -> list[Sample]:
    config = load_config()
    scan, adaptive = config["scan"], config["adaptive"]
    budget_clips = (adaptive["budget"] - scan["glance_frames"]) // scan["clip_frames"]
    used = {s.qid for s in load_samples("nextgqa", root, split, MAIN_COMPARISON, config["seed"])}

    result, lengths = [], {}  # length of every video, read from the video itself as the agent does
    for s in LOADERS["nextgqa"](root, split):
        if s.qid in used:
            continue
        if s.video_path not in lengths:
            with Video(s.video_path, config["model"]["frame_size"]) as video:
                lengths[s.video_path] = video.duration
        clips, _ = clip_grid(lengths[s.video_path], scan["clip_seconds"], scan["max_clips"])
        relation, _, _ = choose_strategy(s.question, scan["why"], scan["use_during"], scan["overview"])
        if len(clips) > budget_clips and relation != "overview":
            result.append(s)
    return result


LOADERS["nextgqa-unused"] = load_unused
