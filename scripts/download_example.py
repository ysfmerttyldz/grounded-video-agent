"""Download the one long video that the notebook follows step by step, and cut its part of 30 minutes.

    python scripts/download_example.py

The long video has 220 MB. It is deleted after the part is cut, and the part is much smaller. This needs ffmpeg.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_data import DATA, HF, fetch  # noqa: E402
from scripts.download_lvbench import cut, open_zip  # noqa: E402
from src.data.samples import Sample  # noqa: E402
from src.lvbench import CHOSEN, LONGER, chosen_questions  # noqa: E402

EXAMPLE = "iA_69g87Ilw_3025"  # Figure 1 of the report


def load_example() -> Sample:
    """The question with its video. Nothing is downloaded a second time."""
    labels = DATA / "lvbench" / "video_info.meta.jsonl"
    if not labels.exists():
        fetch(HF.format(repo="THUDM/LVBench", path=labels.name), labels)
    length = LONGER["lvbench30"]
    sample, start = next((s, start) for s, start in chosen_questions(DATA, length) if s.qid == EXAMPLE)
    if not sample.video_path.exists():
        sample.video_path.parent.mkdir(parents=True, exist_ok=True)
        archive = open_zip(json.loads(CHOSEN.read_text(encoding="utf-8"))[sample.video_id][0])
        entry = next(f for f in archive.infolist() if Path(f.filename).stem == sample.video_id)
        long_video = sample.video_path.parent / f"{sample.video_id}.long"
        with archive.open(entry) as source, open(long_video, "wb") as target:
            shutil.copyfileobj(source, target, 8 * 2**20)
        cut(long_video, start, sample.video_path, length)
        long_video.unlink()
    return sample


if __name__ == "__main__":
    print(load_example().video_path)
