"""The third dataset: choice of the questions and reading the remote archive. No download needed."""

import json

from scripts.download_deveqa import RemoteTar
from src.data.samples import Sample
from src.deveqa import choose, suitable_questions


def question(vid, i, span, answer="Runs.", wrong=("Sits.", "Eats.", "Sings.", "Sleeps.")):
    return {"vid": vid, "qid": f"{vid}_{i}", "timestamp": span, "question": " What does he do?",
            "answer": f" {answer}", "distract_answers": [f" {w}" for w in wrong]}


def test_deveqa_keeps_long_videos_with_short_evidence(tmp_path):
    folder = tmp_path / "deveqa"
    folder.mkdir()
    lengths = {"v_long": 200, "v_short": 60, "v_wide": 200, "v_twice": 200}
    (folder / "activitynet_captions_val1.json").write_text(json.dumps([{"video_id": v, "duration": d} for v, d in lengths.items()]))
    (folder / "activitynet_captions_val2.json").write_text("[]")
    (folder / "DeVE-QA_val.json").write_text(json.dumps([
        question("v_long", 0, [10, 30]), question("v_long", 1, [50, 70]),  # one of the two is kept
        question("v_short", 0, [10, 20]),                                  # video too short
        question("v_wide", 0, [0, 150]),                                   # evidence is most of the video
        question("v_twice", 0, [10, 30], wrong=("runs.", "Eats.", "Sings.", "Sleeps."))]))  # right answer listed twice
    samples = suitable_questions(tmp_path)
    assert [s.video_id for s in samples] == ["v_long"]
    s = samples[0]
    assert s.options[s.answer] == "Runs." and sorted(s.options) == ["Eats.", "Runs.", "Sings.", "Sits.", "Sleeps."]
    assert s.question == "What does he do" and s.segments in ([[10.0, 30.0]], [[50.0, 70.0]])
    assert samples == suitable_questions(tmp_path)  # always the same choice and order


def test_videos_missing_from_the_archive_are_replaced(tmp_path):
    samples = [Sample(f"v{i}_0", f"v{i}", tmp_path, "q", list("abcde"), 0, "event") for i in range(20)]
    everything = {s.video_id for s in samples}
    first = choose(samples, everything, 8)
    lost = first[2].video_id
    second = choose(samples, everything - {lost}, 8)
    assert len(second) == 8 and lost not in {s.video_id for s in second}
    assert [s for s in first if s.video_id != lost] == second[:7]  # the other questions stay


def test_remote_archive_is_read_across_its_parts():
    parts = [b"abcd", b"efg", b"hijkl"]
    tar = RemoteTar.__new__(RemoteTar)
    tar.sizes = [len(p) for p in parts]
    tar._part = lambda i, start, length: parts[i][start:start + length]
    whole = b"".join(parts)
    for start in range(len(whole)):
        for end in range(start, len(whole) + 1):
            assert tar.read(start, end - start) == whole[start:end]
