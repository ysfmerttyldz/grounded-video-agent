"""Download the DeVE-QA labels and only the videos of the chosen questions (about 1 to 2 GB instead of 42 GB).

    python scripts/download_deveqa.py                # the questions in configs/deveqa_questions.json
    python scripts/download_deveqa.py --choose 300   # how that list was made (reads the whole archive index)

The videos are in one uncompressed tar archive that is cut into parts, so every video can be read with range
requests once its place in the archive is known. Safe to resume.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_data import DATA, HF, RAW, fetch  # noqa: E402
from src.deveqa import CHOSEN, choose, load_deveqa, suitable_questions  # noqa: E402

REPO = "friedrichor/ActivityNet_Captions"
PARTS = 8


class RemoteTar:
    """Reads any byte range of the archive, across its parts, over one open connection."""

    def __init__(self):
        self.urls = [HF.format(repo=REPO, path=f"ActivityNet_Videos.tar.part-{i:03d}") for i in range(PARTS)]
        self.sizes = [self._size(u) for u in self.urls]
        self.total, self.signed, self.connection = sum(self.sizes), {}, None

    @staticmethod
    def _open(url: str):
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "dataset-downloader"})
        return urllib.request.urlopen(request, timeout=60)

    def _size(self, url: str) -> int:
        with self._open(url) as r:
            return int(r.headers["Content-Range"].split("/")[1])

    def _part(self, i: int, start: int, length: int) -> bytes:
        for attempt in range(6):
            try:
                if i not in self.signed:  # the real address is signed and expires after a while
                    with self._open(self.urls[i]) as r:
                        self.signed[i] = urlsplit(r.geturl())
                    self.connection = None
                u = self.signed[i]
                if self.connection is None or self.connection.host != u.hostname:
                    self.connection = http.client.HTTPSConnection(u.hostname, timeout=60)
                self.connection.request("GET", f"{u.path}?{u.query}", headers={"Range": f"bytes={start}-{start + length - 1}"})
                r = self.connection.getresponse()
                data = r.read()
                if r.status == 206 and len(data) == length:
                    return data
            except (OSError, http.client.HTTPException):
                pass
            self.signed.pop(i, None)
            self.connection = None
            time.sleep(2 ** attempt)
        raise RuntimeError(f"cannot read part {i} at byte {start}")

    def read(self, offset: int, length: int) -> bytes:
        out = b""
        for i, size in enumerate(self.sizes):
            if not length:
                break
            if offset >= size:
                offset -= size
                continue
            take = min(length, size - offset)
            out += self._part(i, offset, take)
            offset, length = 0, length - take
        return out


def list_archive(tar: RemoteTar, index_file: Path) -> dict[str, list[int]]:
    """Offset and size of every video. Takes about 25 minutes, continues where it stopped."""
    index = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {"next": 0, "files": {}}
    while index["next"] + 512 <= tar.total:
        for _ in range(500):
            header = tar.read(index["next"], 512)
            if not header.strip(b"\0"):  # an empty block ends the archive
                index["next"] = tar.total
                break
            if header[257:262] != b"ustar":
                raise RuntimeError(f"no tar header at byte {index['next']}")
            size = int(header[124:136].strip(b"\0 "), 8)
            name = Path(header[:100].rstrip(b"\0").decode())
            if header[156:157] in (b"0", b"\0") and name.suffix == ".mp4":
                index["files"][name.stem] = [index["next"] + 512, size]
            index["next"] += 512 + (size + 511) // 512 * 512
            if index["next"] + 512 > tar.total:
                break
        index_file.write_text(json.dumps(index), encoding="utf-8")
        print(f"{len(index['files'])} files listed, {100 * index['next'] / tar.total:.0f} %", flush=True)
    return index["files"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--choose", type=int, metavar="N", help="make the list of N questions again instead of using it")
    a = p.parse_args()
    folder, videos = DATA / "deveqa", DATA / "videos" / "deveqa"
    fetch(RAW.format(repo="QHUni/DeVE-QA", path="dataset/DeVE-QA_val.json"), folder / "DeVE-QA_val.json")
    for part in ("val1", "val2"):
        fetch(HF.format(repo=REPO, path=f"activitynet_captions_{part}.json"), folder / f"activitynet_captions_{part}.json")
    tar = RemoteTar()
    if a.choose:
        files = list_archive(tar, folder / "archive_index.json")
        chosen = choose(suitable_questions(DATA), set(files), a.choose)
        lines = [f"{json.dumps(s.qid)}: {files[s.video_id]}" for s in sorted(chosen, key=lambda s: s.qid)]
        CHOSEN.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
    places = json.loads(CHOSEN.read_text(encoding="utf-8"))
    samples = load_deveqa(DATA)
    if len(samples) != len(places):
        raise SystemExit("the question file has changed: some listed questions are missing")
    videos.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(samples, 1):
        offset, size = places[s.qid]
        if not s.video_path.exists() or s.video_path.stat().st_size != size:
            tmp = s.video_path.with_suffix(".mp4.part")
            tmp.write_bytes(tar.read(offset, size))
            tmp.replace(s.video_path)
        if i % 50 == 0 or i == len(samples):
            print(f"{i}/{len(samples)} videos", flush=True)


if __name__ == "__main__":
    main()
