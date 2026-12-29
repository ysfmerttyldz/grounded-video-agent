"""A stronger single-pass VLM: one call and the same 32 frames as the baseline, but it is helped to say WHEN.

Why: on the 1500 test questions the baseline often gives the last timestamps or the whole video as its evidence
. Part of the gain of the scan agent could come from that, so this rival avoids it.
Added on 27 December, after those results. The variant is chosen on val by scripts/choose_grounded.py.
All variants stay a single pass: one prompt, one answer, no second look.

question_first   the question comes before the frames, so the model knows what to look for
named_parts      the same, and the video is cut into 16 named parts: the model names the part that shows the
                 evidence instead of writing a time
question_both    question_first, and the question with its options is repeated after the frames. Added on 28 December
                 because question_first answered much worse than the baseline on val
"""

from __future__ import annotations

import re

from src.agent.scan import window
from src.data.samples import Sample
from src.parsing import parse_answer, parse_json, parse_segment
from src.prediction import Prediction, with_timestamps
from src.video.frames import Video, uniform_times

QUESTION_FIRST = """You will see frames of one video of {duration:.0f} seconds, each preceded by its timestamp.
Watch for the moment that answers this question.
{question}"""
QUESTION_FIRST_END = """Choose the best option and give the time span in seconds that shows the evidence.
The evidence can be anywhere in the video and usually lasts a few seconds.
Reply with JSON only: {"answer": "<A-E>", "segment": [<start>, <end>]}"""

NAMED_PARTS = """You will see one video of {duration:.0f} seconds, cut into {n} parts in order: part 1 to part {n}.
Watch for the part that answers this question.
{question}"""
NAMED_PARTS_END = """Choose the best option and the part of the video that shows the evidence best.
The evidence can be in any part.
Reply with JSON only: {"answer": "<A-E>", "part": <number>}"""


def parse_part(value, n: int) -> int | None:
    """3, "3" or "part 3" -> 3; None if it is not one of the n parts."""
    m = re.fullmatch(r"\s*(?:part\s*)?(\d+)\s*", str(value), re.IGNORECASE)
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= n else None


def run_grounded(sample: Sample, video: Video, vlm, cfg: dict, retriever=None) -> Prediction:
    how = cfg["grounded"]["how"]
    times = uniform_times(0, video.duration, cfg["baseline"]["n_frames"])
    frames = {t: video.frame(t) for t in times}
    if how in ("question_first", "question_both"):
        content = [QUESTION_FIRST.format(duration=video.duration, question=sample.prompt()), *with_timestamps(frames),
                   *([sample.prompt()] if how == "question_both" else []), QUESTION_FIRST_END]
    elif how == "named_parts":
        n = cfg["grounded"]["parts"]
        length = video.duration / n
        content = [NAMED_PARTS.format(duration=video.duration, n=n, question=sample.prompt())]
        for i in range(n):
            content += [f"Part {i + 1}:", *(frames[t] for t in times if i * length <= t < (i + 1) * length)]
        content.append(NAMED_PARTS_END)
    else:
        raise ValueError(f"unknown variant: {how}")

    text = vlm.generate(content)
    reply = parse_json(text)
    if how in ("question_first", "question_both"):
        segment = parse_segment(reply.get("segment"), video.duration)
    else:
        part = parse_part(reply.get("part"), n)
        segment = window((part - 0.5) * length, 5.0, video.duration) if part else None
    return Prediction(parse_answer(reply.get("answer") if reply else text), segment, len(frames), how,
                      [{"step": "answer", "times": times, "raw": text}])
