"""Tolerant parsing of model output. Small VLMs do not always return clean JSON."""

from __future__ import annotations

import json
import re

from src.data.samples import LETTERS


SPAN = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*s?\s*(?:,|-|\u2013|to)\s*(\d+(?:\.\d+)?)\s*s?\s*\]")


def parse_json(text: str) -> dict:
    """First JSON object found in the text, or {} if there is none.

    Time spans such as [1.4 - 4.2] or [1.4s, 4.2s] are not valid JSON but clearly meant, so they are repaired.
    """
    text = SPAN.sub(r"[\1, \2]", text)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def parse_answer(value) -> int | None:
    """'B', 'b.', '(B) red car' -> 1. None if no option letter is given."""
    m = re.match(r"\s*\(?([A-Ea-e])(?![A-Za-z])", str(value)) if value is not None else None
    return LETTERS.index(m.group(1).upper()) if m else None


RELATION = re.compile(r"\b(after|before)\b\s+(.+)$", re.IGNORECASE)
POSITION = re.compile(r"\s*\b(?:right\s+)?(?:(?:at|in|near|towards?)\s+)?(?:the\s+)?(start|beginning|middle|end)\b"
                      r"(?:\s+of\s+(?:the\s+)?(?:video|clip))?\s*$", re.IGNORECASE)


def parse_relation(question: str) -> tuple[str, str, float | None] | None:
    """Split "what did he do after sitting down at the start" into ("after", "sitting down", 0.0).

    The last value is where in the video the event is said to happen (0 = start, 1 = end), if stated.
    Uses only the question text, never the dataset's question type.
    """
    m = RELATION.search(question.strip().rstrip("?"))
    if not m:
        return None
    event, where = m.group(2), None
    if re.match(r"(and|or)\b", event, re.IGNORECASE):  # "before and after": there is no single direction
        return None
    if not question[:m.start()].strip():  # "After sitting down, what did he do": the event ends at the comma
        event = event.split(",")[0]
    if p := POSITION.search(event):
        where = {"start": 0.0, "beginning": 0.0, "middle": 0.5, "end": 1.0}[p.group(1).lower()]
        event = event[:p.start()] or event
    return m.group(1).lower(), event.strip(), where


DURING = re.compile(r"\b(?:when|while|as)\b\s+(.+)$", re.IGNORECASE)
WHY_HOW = re.compile(r"^(?:why|how)\s+(?:do|does|did|is|are|was|were|can|could|has|have|had|would|will)\s+(?!you\b)(.+)$", re.IGNORECASE)


def parse_anchor(question: str) -> tuple[str | None, str | None, float | None]:
    """The moment that a question of any type names: (relation, event, where in the video).

    after / before   "what did he do after sitting down"          evidence next to the event, in that order
    during           "what is she wearing while running",         evidence at the same time as the event
                     "why did the girl lean back at the start"    (why and how questions: the event is what they ask about)
    None             "where is this happening"                    no event to look for
    Uses only the question text, never the dataset's question type.
    """
    text = question.strip().rstrip("?").strip()
    if parsed := parse_relation(text):
        return parsed
    where = None
    if p := POSITION.search(text):
        where = {"start": 0.0, "beginning": 0.0, "middle": 0.5, "end": 1.0}[p.group(1).lower()]
        text = text[:p.start()].strip()
    if (m := DURING.search(text)) and m.start() > 0:
        event = m.group(1)
    elif m and "," in m.group(1):  # "While running, what is she wearing": the event ends at the comma
        event = m.group(1).split(",")[0]
    elif m := WHY_HOW.search(text):
        event = m.group(1)
    else:
        return None, None, where
    return "during", event.strip(), where


def choose_strategy(question: str, why: str = "during", during: bool = True,
                    overview: bool = False) -> tuple[str | None, str | None, float | None]:
    """How to search for the evidence: like parse_anchor, with two more relations.

    cause      why questions: the reason is visible shortly before the event or during it
    overview   where and how many: no single moment holds the answer, so look at the whole video instead of scanning
    why        relation used for why questions: "cause", "during" or "none" (scan for the options alone)
    during     False = no event for the other questions about something at the same time
    """
    relation, event, where = parse_anchor(question)
    if relation == "during":
        if re.match(r"\s*why\b", question, re.IGNORECASE):
            relation = why if why != "none" else None
        elif not during:
            relation = None
        if relation is None:
            return None, None, None
    elif relation is None and overview and re.match(r"\s*(?:where|how many)\b", question, re.IGNORECASE):
        return "overview", None, None
    return relation, event, where


def parse_float(value, default: float | None = None) -> float | None:
    """Leading number of a value such as 12, "12.5" or "12.5s"; the default if there is none."""
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*$", str(value))
    return float(m.group(1)) if m else default


def parse_segment(value, duration: float, min_len: float = 1.0) -> list[float] | None:
    """Clamp to the video and enforce a minimum length.

    The official metric gives IoP = 1 to a zero-length segment inside the ground truth,
    so point predictions would inflate the grounding score.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    numbers = [parse_float(v) for v in value]
    if None in numbers:
        return None
    t0, t1 = sorted(min(max(v, 0.0), duration) for v in numbers)
    if t1 - t0 < min_len:
        mid = (t0 + t1) / 2
        t0 = max(0.0, min(mid - min_len / 2, duration - min_len))
        t1 = min(duration, t0 + min_len)
    return [round(t0, 2), round(t1, 2)]
