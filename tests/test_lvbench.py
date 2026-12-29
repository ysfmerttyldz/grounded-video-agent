"""LVBench: choice of the questions and the place of the evidence in the 5-minute part."""

import io
import json
import zipfile

from scripts.download_lvbench import RemoteFile
from src.lvbench import choose_videos, seconds, suitable_questions


def test_rule_and_place_of_the_evidence(tmp_path):
    def q(uid, text, time, kind="event understanding"):
        return {"uid": str(uid), "question": f"{text}\n(A) a\n(B) b\n(C) c\n(D) d", "answer": "C", "question_type": [kind], "time_reference": time}

    video = {"key": "a_b", "video_info": {"duration_minutes": 31}, "qa": [
        q(1, "What does she eat?", "00:30-00:50"), q(2, "What does she drink?", "30:30-30:50"), q(3, "What happens at 10:20?", "10:00-10:30"),
        q(4, "What is red?", "10:00-10:02"), q(5, "What is blue?", "10:00-12:00"), q(6, "When?", "10:00-10:30", "temporal grounding")]}
    (tmp_path / "lvbench").mkdir()
    (tmp_path / "lvbench" / "video_info.meta.jsonl").write_text(json.dumps(video), encoding="utf-8")
    questions = suitable_questions(tmp_path)
    assert [s.qid for s, _ in questions] == ["a_b_1", "a_b_2"]
    for s, part in questions:
        (start, end), = s.segments
        assert 0 <= start < end <= 300.01 and abs(end - start - 20) < 0.02 and 0 <= part <= 31 * 60 - 300
        assert s.answer == 2 and s.options == ["a", "b", "c", "d"]
    assert seconds("01:00:05") == 3605
    assert choose_videos(questions, {"a_b": 5}) == ["a_b"] and choose_videos(questions, {"a_b": 11e9}) == []


def test_one_file_of_an_archive():
    class Parts:
        def __init__(self, data):
            self.data, self.total = data, len(data)

        def read(self, offset, length):
            return self.data[offset:offset + length]

    whole = io.BytesIO()
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("videos/a.mp4", b"a" * 5000)
        z.writestr("videos/b.mp4", bytes(range(256)) * 40)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(Parts(whole.getvalue())), 1024)) as z:
        assert z.read("videos/b.mp4") == bytes(range(256)) * 40
