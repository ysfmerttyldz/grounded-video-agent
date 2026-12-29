# Data

Everything in this folder except this README is git-ignored. The report uses NExT-GQA, DeVE-QA and LVBench. Recreate the folder with:

```bash
pip install remotezip
python scripts/download_data.py --annotations
python scripts/download_data.py --nextqa-videos
python scripts/download_deveqa.py                                  # ~1.2 GB, only the 300 videos that are used
python scripts/download_lvbench.py --long                          # ~9 GB, keeps only the parts that are used (needs ffmpeg)
python scripts/download_example.py                                 # only the long video of the notebook
```

## Layout

```
data/
├── nextqa/       train.csv, val.csv, test.csv, map_vid_vidorID.json
├── nextgqa/      val.csv, test.csv (+ train.csv),
│                 gsub_{val,test}.json        # ground-truth temporal segments (seconds)
│                 frame2time_{val,test}.json, upbd_{val,test}.json, map_vid_vidorID.json
├── deveqa/       DeVE-QA_val.json (the test questions), activitynet_captions_val{1,2}.json (video lengths)
├── lvbench/      video_info.meta.jsonl (questions and evidence times)
└── videos/
    ├── nextqa/     <video_id>.mp4   # 1570 videos = NExT-QA val (570) + test (1000)
    ├── deveqa/     <video_id>.mp4   # 300 ActivityNet videos of 2 to 4 minutes
    └── lvbench/, lvbench15/, lvbench30/   <qid>.mp4   # parts of 5, 15 and 30 minutes, one per question
```

## Statistics

| Split | Questions | Videos | Notes |
|---|---|---|---|
| NExT-QA train | 34,132 | 3,870 | annotations only, no videos downloaded (no training planned) |
| NExT-QA val | 4,996 | 570 | C 2607 / T 1612 / D 777 |
| NExT-QA test | 8,564 | 1,000 | C 4502 / T 2657 / D 1405 |
| NExT-GQA val | 3,358 | 567 | causal + temporal only, with grounding segments |
| NExT-GQA test | 5,553 | 990 | causal + temporal only, with grounding segments |
| DeVE-QA test | 24,963 | 3,463 | 1,146 videos of two minutes and more with a question that fits our conditions, 300 used |
| LVBench | 201 | 39 | questions with short evidence that do not concern the whole video, each asked at three lengths |

NExT-GQA val/test videos are a subset of the NExT-QA val/test videos, so one video folder serves both.

## Sources and licences

- NExT-QA: https://github.com/doc-doc/NExT-QA (MIT). Videos come from VidOR / YFCC100M (research use).
- NExT-GQA: https://github.com/doc-doc/NExT-GQA (MIT).
- DeVE-QA: https://github.com/QHUni/DeVE-QA (no licence file). Videos come from ActivityNet (YouTube, research use), mirror: https://huggingface.co/datasets/friedrichor/ActivityNet_Captions. Neither is redistributed here.
- LVBench: https://huggingface.co/datasets/THUDM/LVBench (labels), videos from https://huggingface.co/datasets/lmms-lab/LVBench (YouTube, research use). Neither is redistributed here.
- Video mirrors: https://huggingface.co/datasets/lmms-lab/NExTQA
