"""Scan agent: scan the video for evidence, then compare the strongest answers closely while it is unsure.

Small VLMs are poor at saying *when* something happens, but good at saying *whether* a short clip shows it
(FV-Action, arXiv 2608.08315; REZE, arXiv 2608.04480). So this agent never asks for a timestamp:

  glance     answer probabilities from frames of the whole video
  scan       for every short clip: P(yes) that it shows the event of the question, and each answer option
  strategy   read from the question text (choose_strategy). Most questions name an event: "after he sat down",
             "while running", "why did the girl lean back"; the relation says where the evidence is: after, before,
             during, or cause (just before the event or during it). "where" and "how many" can get an overview
             instead of the scan: the glance, and all frames at 1 fps if it is not certain
  combine    evidence for option o at time t = option visible at t AND event visible shortly before t ("after"),
             shortly after t ("before"), around t ("during") or from around t to shortly after it ("cause").
             Without an event the option alone decides
  loop       while the answer is not certain: look closely at the best moments, update the belief
             single     the moment of the most believed option
             duel       the moments of the two most believed options side by side
             duel_wide  the same, plus frames of the whole video

Stopping rule (first one that applies):
  sure       one option has enough of the belief
  confirmed  (single only) the close look picks the tested option with enough confidence
  settled    the most believed option or pair was already tested
  budget     the maximum number of close looks was reached
  overview   the whole video was seen (overview questions only)
"""

from __future__ import annotations

import numpy as np

from src.data.samples import LETTERS, Sample
from src.parsing import choose_strategy
from src.prediction import Prediction, with_timestamps
from src.video.frames import Video, uniform_times

SHOWS = "Does this clip show the following: {what}? Answer Yes or No."

SUPPORTS = """A question about this video: {question}?
Proposed answer: {what}
Does this clip show the moment that supports this answer? Answer Yes or No."""

ANSWER = """The images are frames of one video of {duration:.0f} seconds, each preceded by its timestamp.
{question}

Answer the question from the frames. Reply with the option letter only."""

EPS = 1e-4  # keeps the logarithm finite


def clip_grid(duration: float, seconds: float, max_clips: int) -> tuple[np.ndarray, float]:
    """Centres of equally long clips that cover the video, and their length."""
    n = max(1, min(max_clips, round(duration / seconds)))
    return np.array(uniform_times(0, duration, n)), duration / n


def evidence_curves(options: np.ndarray, event: np.ndarray | None, centres: np.ndarray, relation: str | None,
                    horizon: float, overlap: float = 0.0) -> np.ndarray:
    """Evidence per option and clip. options: (n_options, n_clips), event: (n_clips,), all probabilities.

    With an event, a clip only counts if the event is visible at most `horizon` seconds before it
    ("after") or after it ("before"), or at most `overlap` seconds away ("during"). "cause" allows
    both: the option before the event or at the same time. The geometric mean asks for option and event.
    """
    if event is None:
        return options
    gap = centres[:, None] - centres[None, :]  # time of the option clip minus time of the event clip
    if relation == "during":
        allowed = (np.abs(gap) <= overlap) | (gap == 0)
    elif relation == "cause":
        allowed = ((gap >= -horizon) & (gap <= overlap)) | (gap == 0)
    else:
        gap = -gap if relation == "before" else gap
        allowed = (gap >= 0) & (gap <= horizon)
    near = np.where(allowed, event[None, :], 0.0).max(1)
    return np.sqrt(options * near)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def window(centre: float, width: float, duration: float) -> list[float]:
    """A span of the given width around the centre, moved inside the video."""
    width = min(width, duration)
    start = min(max(0.0, centre - width / 2), duration - width)
    return [round(start, 2), round(start + width, 2)]


def run_scan(sample: Sample, video: Video, vlm, cfg: dict, retriever=None) -> Prediction:
    c = cfg["scan"]
    seen: dict[float, object] = {}
    trace: list[dict] = []

    def look(times: list[float]) -> dict:
        for t in times:
            if t not in seen:
                seen[t] = video.frame(t)
        return {t: seen[t] for t in times}

    def answer_probs(step: str, times: list[float]) -> np.ndarray:
        prompt = ANSWER.format(duration=video.duration, question=sample.prompt())
        probs = vlm.choose(with_timestamps(look(times)) + [prompt], list(LETTERS[:len(sample.options)]))
        trace.append({"step": step, "times": times, "raw": str([float(p) for p in probs])})
        return np.array(probs)

    # Glance: what does the whole video suggest?
    glance = answer_probs("glance", uniform_times(0, video.duration, c["glance_frames"]))

    # Scan: one short clip at a time, several yes/no questions per clip.
    relation, event_text, where = (choose_strategy(sample.question, c["why"], c["use_during"], c["overview"])
                                   if c["use_event"] else (None, None, None))
    if relation == "overview":
        belief = np.log(glance + EPS)
        if glance.max() < c["sure"]:
            n = min(c["overview_frames"], max(1, round(video.duration)))
            belief = belief + np.log(answer_probs("overview", uniform_times(0, video.duration, n)) + EPS)
        # The scene or the count is visible throughout, so the middle is as good as any other moment.
        return Prediction(int(belief.argmax()), window(video.duration / 2, c["window_seconds"], video.duration),
                          len(seen), "overview", trace)
    centres, length = clip_grid(video.duration, c["clip_seconds"], c["max_clips"])
    option_prompt = {"shows": SHOWS, "supports": SUPPORTS}[c["wording"]]
    questions = ([SHOWS.format(what=event_text)] if relation else []) + [
        option_prompt.format(what=o, question=sample.question) for o in sample.options]
    rows = []
    for centre in centres:
        times = [round(float(centre + k * length / c["clip_frames"]), 2)
                 for k in np.arange(c["clip_frames"]) - (c["clip_frames"] - 1) / 2]
        rows.append([p[0] for p in vlm.choose_many(list(look(times).values()), questions, ["Yes", "No"])])
    curves = np.array(rows).T  # (question, clip)
    event, options = (curves[0], curves[1:]) if relation else (None, curves)
    if where is not None:  # "at the start / in the middle / at the end" of the video
        prior = np.exp(-c["position_weight"] * np.abs(centres / video.duration - where))
        event, options = (event * prior, options) if relation else (event, options * prior)
    evidence = evidence_curves(options, event, centres, relation, c["horizon"], c["overlap"])
    trace.append({"step": "scan", "times": centres.tolist(), "relation": relation, "event_text": event_text, "where": where,
                  "event": None if event is None else event.tolist(), "options": options.tolist()})  # not rounded: replays need it

    # Loop: look closely at the best moments while the answer is not certain.
    best = [window(float(centres[i]), c["window_seconds"], video.duration) for i in evidence.argmax(1)]
    belief = np.log(glance + EPS) + c["evidence_weight"] * np.log(evidence.max(1) + EPS)
    n_options = {"single": 1, "duel": 2, "duel_wide": 2}[c["loop"]]

    def moment(option: int) -> list[float]:
        """Frame times around the best moment of an option, with some context on both sides."""
        return uniform_times(*window(sum(best[option]) / 2, 2 * c["window_seconds"], video.duration), c["close_frames"])

    tested: list[set[int]] = []
    stop = "budget"
    for _ in range(c["max_hypotheses"]):
        if softmax(belief).max() >= c["sure"]:
            stop = "sure"
            break
        rivals = [int(i) for i in belief.argsort(kind="stable")[::-1][:n_options]] if n_options > 1 else [int(belief.argmax())]
        if set(rivals) in tested:
            stop = "settled"
            break
        tested.append(set(rivals))
        times = [t for h in rivals for t in moment(h)]
        if c["loop"] == "duel_wide":
            times += uniform_times(0, video.duration, c["context_frames"])
        names = " against ".join(f"{LETTERS[h]} at {best[h][0]:.1f}-{best[h][1]:.1f}s" for h in rivals)
        close = answer_probs(f"test {names}", sorted(set(times)))
        belief = belief + np.log(close + EPS)
        if c["loop"] == "single" and close.argmax() == rivals[0] and close[rivals[0]] >= c["confidence"]:
            belief[rivals[0]] = np.inf
            stop = "confirmed"
            break
    answer = int(belief.argmax())
    return Prediction(answer, best[answer], len(seen), stop, trace)
