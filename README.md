<div align="center">

# Agentic Temporal Search for<br>Grounded Video Question Answering

**Yusuf Mert Yıldız** &nbsp;&nbsp;·&nbsp;&nbsp; **Yavuz Bahadır Taşkıran** 

Hacettepe University

*AID 401: Fundamentals of Computer Vision, course project*

[![Report](https://img.shields.io/badge/Report-PDF-b31b1b)](report/report.pdf) [![Supplement](https://img.shields.io/badge/Supplement-PDF-1F4E9E)](report/supplement.pdf) [![Notebook](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](notebooks/AID401_project.ipynb) [![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)

[Project page](https://ysfmerttyldz.github.io/grounded-video-agent/) · [Report](report/report.pdf) · [Overview](#overview) · [Method](#method) · [Results](#results) · [Setup](#setup) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

<img src="report/figures/fig_zoom.png" width="88%" alt="From 30 minutes to five seconds: the agent scans the video, opens the best parts and finds the moment of the evidence">

</div>

> **A correct answer is not enough.** Asked *"What is in the bedside table's drawer?"* about a video of 30 minutes, both methods answer *disposable slippers*. The single pass points to a moment four minutes too early. Our agent scans the video, goes deeper from coarse to fine and finds the five seconds in which the drawer is open.

## Overview

Vision-language models often answer questions about a video correctly without having seen the moment that supports the answer. We build a **training-free agent** that searches the video and returns an answer together with its evidence.

- **It searches from coarse to fine.** The agent looks at every part of the video once, opens the most promising places, goes deeper or returns to another place, and checks the best ones again.
- **It finds better evidence with a small model.** On videos of 30 minutes, Qwen2.5-VL-7B gives a correct answer with correct evidence for 27 instead of 3 of 201 questions.
- **We test where the gain comes from.** A baseline with evenly spread looks and an ablation of every step separate looking more often from searching. Looking more often brings most of the gain.
- **We test when it helps.** With the larger Qwen4-35B, the agent is not certainly better than a single pass.

## Method

<div align="center">
<img src="report/figures/fig_overview.png" width="92%" alt="Overview of the search agent">
</div>

| Step | What happens | Images |
|:--|:--|--:|
| **1. Global view** | The model sees 32 frames of the whole video and gives a first belief over the options. Simple rules find the event in the question and when the evidence is expected. | 32 |
| **2. Scan** | The agent looks at each of up to 48 parts of the video. The model answers with yes or no whether the event is visible and whether the part supports each option. | 144 |
| **3. Search** | All places stay in one list. The agent always opens the best one, looks at its pieces, and goes deeper or returns to another place. | 96 |
| **4. Check** | The six best places are looked at again with more frames. The agent returns the most likely option and five seconds around its best evidence. | 48 |

The model is never asked for a timestamp, because small models recognize an event better than they can say when it happens. The next place is chosen by a fixed rule on the probabilities of the model. The agent only cuts parts that are long enough, so in videos below six minutes it uses the scan and the check alone. The code is in [`src/long_search.py`](src/long_search.py), and prompts, rules and pseudocode are in the [supplement](report/supplement.pdf).

## Results

**Acc@GQA** (%) is the share of questions with a correct answer **and** correct evidence (at least half of the predicted segment lies inside the annotated one). All methods return segments of five seconds.

<div align="center">

<table>
<thead>
<tr><th align="left">Model</th><th align="left">Dataset</th><th>Questions</th><th>Single pass</th><th>Even looks</th><th>Search agent (ours)</th><th>Gain over single pass</th><th>Gain over even looks</th></tr>
</thead>
<tbody align="center">
<tr><td align="left">Qwen2.5-VL-7B</td><td align="left">NExT-GQA</td><td>1,500</td><td>31.7</td><td>–</td><td><b>41.5</b></td><td><b>+9.7</b> <sub>[+7.2, +12.3]</sub></td><td>–</td></tr>
<tr><td align="left">Qwen2.5-VL-7B</td><td align="left">DeVE-QA</td><td>300</td><td>20.7</td><td>32.0</td><td><b>33.3</b></td><td><b>+12.7</b> <sub>[+6.3, +19.0]</sub></td><td>+1.3 <sub>[-3.3, +5.7]</sub></td></tr>
<tr><td align="left">Qwen2.5-VL-7B</td><td align="left">LVBench, 5 min</td><td>201</td><td>10.9</td><td><b>30.3</b></td><td>26.9</td><td><b>+15.9</b> <sub>[+9.9, +21.5]</sub></td><td>-3.5 <sub>[-7.4, +0.4]</sub></td></tr>
<tr><td align="left">Qwen2.5-VL-7B</td><td align="left">LVBench, 15 min</td><td>201</td><td>2.5</td><td>13.9</td><td><b>15.4</b></td><td><b>+12.9</b> <sub>[+7.3, +18.4]</sub></td><td>+1.5 <sub>[-4.1, +7.0]</sub></td></tr>
<tr><td align="left">Qwen2.5-VL-7B</td><td align="left">LVBench, 30 min</td><td>201</td><td>1.5</td><td>8.5</td><td><b>13.4</b></td><td><b>+11.9</b> <sub>[+7.5, +16.1]</sub></td><td>+5.0 <sub>[+0.0, +10.3]</sub></td></tr>
<tr><td align="left">Qwen4-35B</td><td align="left">NExT-GQA</td><td>200</td><td>45.5</td><td>44.0</td><td><b>46.5</b></td><td>+1.0 <sub>[-6.0, +8.3]</sub></td><td>+2.5 <sub>[-2.6, +7.8]</sub></td></tr>
<tr><td align="left">Qwen4-35B</td><td align="left">DeVE-QA</td><td>300</td><td><b>28.3</b></td><td>25.0</td><td>25.0</td><td>-3.3 <sub>[-9.0, +2.3]</sub></td><td>+0.0 <sub>[-4.7, +4.7]</sub></td></tr>
<tr><td align="left">Qwen4-35B</td><td align="left">LVBench, 5 min</td><td>201</td><td><b>30.3</b></td><td>25.4</td><td>28.9</td><td>-1.5 <sub>[-8.0, +4.7]</sub></td><td><b>+3.5</b> <sub>[+0.9, +6.2]</sub></td></tr>
<tr><td align="left">Qwen4-35B</td><td align="left">LVBench, 15 min</td><td>201</td><td>15.9</td><td>15.4</td><td><b>18.9</b></td><td>+3.0 <sub>[-4.1, +9.3]</sub></td><td>+3.5 <sub>[-1.6, +8.7]</sub></td></tr>
<tr><td align="left">Qwen4-35B</td><td align="left">LVBench, 30 min</td><td>201</td><td>7.5</td><td>9.0</td><td><b>11.9</b></td><td>+4.5 <sub>[-1.7, +10.8]</sub></td><td>+3.0 <sub>[-1.1, +7.2]</sub></td></tr>
</tbody>
</table>

</div>

Brackets are 95 % bootstrap intervals over videos, and bold gains have an interval above zero. *Even looks* is a baseline that spends nearly the same number of images as the agent on evenly spread places. We did not complete the even looks of Qwen2.5-VL-7B on NExT-GQA because of the computational cost.

<div align="center">
<img src="report/figures/fig_results.png" width="92%" alt="Acc@GQA of both models and the contribution of every step">
</div>

### Limitations

- **Better evidence for the smaller model only.** With Qwen4-35B, all intervals of the gain over the single pass include zero, and its answers on videos of 15 and 30 minutes are slightly less accurate with the agent.
- **The search alone is not proven.** The even looks have no check. Without its own check, the agent is no longer certainly better than they are, taking all runs on videos of 15 and 30 minutes together. If the even looks get the same check, both are about equal (+0.5 points, interval −1.9 to +2.9).
- **Designed on LVBench.** The agent was designed after a study of errors on LVBench, so its gain there should be confirmed on new questions.
- **Missing comparisons.** A single pass with as many images as the agent and a published method are not compared on the long videos.
- **More computation.** On videos of 30 minutes, the agent needs about ten times the images and twelve times the time of a single pass. Over the API, 1,000 questions cost 5 to 10 dollars instead of about 0.25.

## Setup

```bash
git clone https://github.com/ysfmerttyldz/grounded-video-agent.git
cd grounded-video-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the CUDA build of torch first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

**Data**

| Dataset | Questions we use | Download |
|:--|:--|:--|
| [NExT-GQA](https://github.com/doc-doc/NExT-GQA) | 1,500 random test questions | `python scripts/download_data.py --annotations --nextqa-videos` (6.6 GB) |
| [DeVE-QA](https://github.com/QHUni/DeVE-QA) | 300 test questions | `python scripts/download_deveqa.py` (1.2 GB) |
| [LVBench](https://huggingface.co/datasets/THUDM/LVBench) | 201 questions, asked on parts of 5, 15 and 30 minutes | `python scripts/download_lvbench.py --long` (9 GB, needs ffmpeg) |

The data is not part of this repository. If it is in another folder, set `AID401_DATA` to its path. Layout, statistics and licences are in [data/README.md](data/README.md). The notebook and all runs of the 7B model need no API key. The runs of the 35B model read `OPENROUTER_API_KEY` from the environment. All variables are listed in [.env.example](.env.example), and no key is stored in this repository.

## Run the notebook

The [notebook](notebooks/AID401_project.ipynb) needs an NVIDIA GPU with 12 GB of memory and no API key. It downloads the model, the videos of its live questions and one long video (220 MB) on its own.

**On Google Colab**

1. Open the [notebook in Colab](https://colab.research.google.com/github/ysfmerttyldz/grounded-video-agent/blob/main/notebooks/AID401_project.ipynb).
2. Choose a GPU under *Runtime → Change runtime type*.
3. Choose *Runtime → Run all*. The first cell downloads this repository and installs the packages. The message that no Hugging Face token was found can be ignored.
4. Check that every cell has finished without an error and that no warning about a fake model appears.
5. To keep the outputs, choose *File → Download → Download .ipynb*, replace `notebooks/AID401_project.ipynb` with this file and commit it.

**On a local computer**, follow the steps under Setup and install [ffmpeg](https://ffmpeg.org). Then start `jupyter notebook notebooks/AID401_project.ipynb` and choose *Run → Run All Cells*.

The notebook has three modes. **Replay** is always active and computes all tables and figures from our stored predictions. **Live sample** is the default and runs the three methods on 20 questions of NExT-GQA, next to one video of 30 minutes. **Live full** runs all 1,500 questions of NExT-GQA and takes many hours. It starts with the environment variable `AID401_N=1500`.

## Reproduce the results

The easiest start is the [notebook](notebooks/AID401_project.ipynb). It explains the baseline and the agent, runs both on a few questions and computes all results from the stored predictions in [`results/raw/final`](results/raw/final).

```bash
pytest                                                          # fast tests, no GPU

# Run single pass, even looks and agent again with the 7B, then compare with our stored results
python scripts/reproduce.py --dataset nextgqa --n 100           # the first 100 questions, without --n all 1,500
python scripts/reproduce.py --dataset deveqa
python scripts/reproduce.py --dataset lvbench30                 # after scripts/download_lvbench.py --long

python scripts/make_search_tables.py                            # tables and numbers of the report
python scripts/make_search_figures.py                           # figures of the report
```

New answers go to `results/runs/reproduced` and are never mixed with our stored results. The two `make_search` scripts read only the stored results. The other `run_` scripts are the ones that made them, partly on several machines, and they continue our files instead of starting again.

The exact package versions of our environment are in [`requirements-lock.txt`](requirements-lock.txt).

Inside the scripts, the search agent takes the global view and its first looks from the record of an earlier agent, so nothing is computed twice. The agent in the notebook does everything on its own, and a test checks that both give the same result.

<details>
<summary><b>Repository layout</b></summary>

```
notebooks/   the notebook of the project
docs/        the project page
report/      report and supplement (LaTeX, PDF) with all figures and tables
configs/     all settings and the lists of questions
scripts/     downloads, runs, analyses, tables and figures
src/
  long_search.py   the search agent and the control with even looks
  agent/       earlier agents, scores of clips, prompts
  baselines/   single pass
  data/        datasets in one common format
  eval/        metrics, bootstrap, cost
  models/      Qwen2.5-VL, token and time meter
  video/       frames of a video
tests/       fast tests without data or GPU
results/     stored predictions (raw/final: the final ones, one file per run)
```

</details>

## Citation

This is a course project and not a published paper. If it is useful for you, you can cite the repository:

```bibtex
@misc{yildiz2026agentic,
  title  = {Agentic Temporal Search for Grounded Video Question Answering},
  author = {Y{\i}ld{\i}z, Yusuf Mert and Ta{\c{s}}k{\i}ran, Yavuz Bahad{\i}r},
  year   = {2026},
  note   = {AID 401 course project, Hacettepe University},
  url    = {https://github.com/ysfmerttyldz/grounded-video-agent}
}
```

## Acknowledgements

We thank the authors of [Qwen2.5-VL](https://arxiv.org/abs/2502.13923), [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), [NExT-GQA](https://arxiv.org/abs/2309.01327), [DeVE-QA](https://arxiv.org/abs/2409.04388) and [LVBench](https://arxiv.org/abs/2406.08035) for their models and data. Our clip questions follow [FV-Action](https://arxiv.org/abs/2608.08315) and [REZE](https://arxiv.org/abs/2608.04480). We used Claude Code in this project.
