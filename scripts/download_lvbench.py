"""Download the LVBench labels and the chosen long videos (9 GB instead of 62 GB) and cut the 5-minute parts.

    python scripts/download_lvbench.py             the videos in configs/lvbench_videos.json; needs ffmpeg
    python scripts/download_lvbench.py --long      also parts of 15 and 30 minutes for the same questions (smaller files)
    python scripts/download_lvbench.py --long --skip FILE    without the parts in FILE, one "folder/name.mp4" per line
    python scripts/download_lvbench.py --choose    how that list was made (reads only the contents of the archives)

Every long video is deleted after its parts are cut. No account is needed. Safe to resume.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_data import DATA, HF, fetch  # noqa: E402
from scripts.download_deveqa import RemoteTar  # noqa: E402
from src.lvbench import CHOSEN, PART_SECONDS, choose_videos, LONGER, chosen_questions, suitable_questions  # noqa: E402

REPO = "lmms-lab/LVBench"
FREE = 4e9  # bytes of the disk that always stay free


class RemoteFile(io.RawIOBase):
    """What zipfile needs: a file that can be read at any place."""

    def __init__(self, parts):
        self.parts, self.place = parts, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.place

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = offset + (0, self.place, self.parts.total)[whence]
        return self.place

    def readinto(self, buffer) -> int:
        data = self.parts.read(self.place, min(len(buffer), max(0, self.parts.total - self.place)))
        buffer[:len(data)] = data
        self.place += len(data)
        return len(data)


class RemoteZip(RemoteTar):
    """One archive, read as a file."""

    def __init__(self, name: str):
        self.urls = [HF.format(repo=REPO, path=name)]
        self.sizes = [self._size(self.urls[0])]
        self.total, self.signed, self.connection = self.sizes[0], {}, None


def open_zip(name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(RemoteZip(name)), 8 * 2**20))


def choose() -> None:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=60) as r:
        names = sorted(f["rfilename"] for f in json.load(r)["siblings"] if f["rfilename"].endswith(".zip"))
    places = {Path(f.filename).stem: [name, f.file_size] for name in names for f in open_zip(name).infolist() if f.filename.endswith(".mp4")}
    chosen = choose_videos(suitable_questions(DATA), {v: size for v, (_, size) in places.items()})
    lines = [f"{json.dumps(v)}: {json.dumps(places[v])}" for v in sorted(chosen)]
    CHOSEN.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


def cut(source: Path, start: float, target: Path, length: int = PART_SECONDS) -> None:
    """A part of the video without sound, small and with many key frames, so that single frames are read fast."""
    tmp = target.with_suffix(".part.mp4")
    while shutil.disk_usage(target.parent).free < FREE:  # wait until parts that were used are deleted
        time.sleep(20)
    # The models see single frames of at most 448 pixels.
    rate, side, quality = (10, 480, 20) if length == PART_SECONDS else (5, 360, 23) if length <= 900 else (2, 360, 23)
    command = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source), "-t", str(length), "-an",
               "-vf", f"fps={rate},scale='if(gt(iw,ih),-2,{side})':'if(gt(iw,ih),{side},-2)'", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", str(quality), "-g", "20", "-pix_fmt", "yuv420p", str(tmp)]
    for attempt in range(10):  # when the memory of the computer is full, a program may not start or may stop: try again
        try:
            subprocess.run(command, check=True)
            break
        except (OSError, subprocess.CalledProcessError):
            if attempt == 9:
                raise
            time.sleep(20)
    tmp.replace(target)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--choose", action="store_true", help="make the list of the videos again and stop")
    p.add_argument("--long", action="store_true", help="cut the parts of 15 and 30 minutes too")
    p.add_argument("--jobs", type=int, default=2, help="parts that are cut at the same time")
    p.add_argument("--free", type=float, default=4, help="GB of the disk that always stay free")
    p.add_argument("--skip", type=Path, help="text file with parts that are not needed any more")
    a = p.parse_args()
    global FREE
    FREE = a.free * 1e9
    fetch(HF.format(repo="THUDM/LVBench", path="video_info.meta.jsonl"), DATA / "lvbench" / "video_info.meta.jsonl")
    if a.choose:
        choose()
    places, questions = json.loads(CHOSEN.read_text(encoding="utf-8")), chosen_questions(DATA)
    print(f"{len(places)} videos, {len(questions)} questions, {sum(size for _, size in places.values()) / 1e9:.1f} GB", flush=True)
    if a.choose:
        return
    folder = DATA / "videos" / "lvbench"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = [(s, part, PART_SECONDS) for s, part in questions]
    if a.long:
        for name, length in LONGER.items():
            pairs += [(s, part, length) for s, part in chosen_questions(DATA, length)]
            (DATA / "videos" / name).mkdir(exist_ok=True)
    if a.skip:
        skip = set(a.skip.read_text(encoding="utf-8").split())
        pairs = [x for x in pairs if f"{x[0].video_path.parent.name}/{x[0].video_path.name}" not in skip]
    archives: dict[str, zipfile.ZipFile] = {}
    for i, (video, (name, _)) in enumerate(sorted(places.items(), key=lambda x: x[1]), 1):
        missing = [(s, part, length) for s, part, length in pairs if s.video_id == video and not s.video_path.exists()]
        if missing:
            archives[name] = archives.get(name) or open_zip(name)
            entry = next(f for f in archives[name].infolist() if Path(f.filename).stem == video)
            long_video = folder / f"{video}.long"
            with archives[name].open(entry) as source, open(long_video, "wb") as target:
                shutil.copyfileobj(source, target, 8 * 2**20)
            with ThreadPoolExecutor(a.jobs) as pool:
                list(pool.map(lambda pair: cut(long_video, pair[1], pair[0].video_path, pair[2]), missing))
            long_video.unlink()
        print(f"{i}/{len(places)} videos", flush=True)


if __name__ == "__main__":
    main()
