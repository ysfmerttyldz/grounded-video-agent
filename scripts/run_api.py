"""The same single pass and the same agent with larger Qwen models, over the OpenRouter API.

    python scripts/run_api.py --check                   # one question: does the API return usable probabilities?
    python scripts/run_api.py --n 50 --max-cost 3       # single pass and agent on the first 50 questions

This costs money. The key comes from the environment variable OPENROUTER_API_KEY and is never printed or stored.
The run stops as soon as the cost reported by OpenRouter reaches --max-cost.
Questions: 200 of the 1500 test questions of NExT-GQA, drawn and ordered at random with a fixed seed and without a look at
any result. A smaller --n takes the first ones, so a later call with a larger --n continues. The 7B model has stored results
on the same questions; scripts/api_table.py compares them. (A first trial used 5 validation questions.)

Differences to the local model: 72 instead of 7 billion parameters, 8-bit instead of 4-bit, and frames are sent as JPEG
(quality 95). Prompts, frames, rules and settings are the same. The API returns the 20 (Qwen4-Max: 5) most likely next tokens; a label
that is not among them gets the probability of the last one, which is an upper bound.
--model qwen4max uses Qwen4-Max instead: a newer closed model of unknown size, here without its reasoning mode.
--model qwen435b uses Qwen4-35B-A3B, an open model of the same series (35 billion parameters, 3 billion active, not quantized).
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.deveqa  # noqa: E402, F401  (registers the dataset)
import src.lvbench  # noqa: E402, F401  (registers the dataset)
from src.config import ROOT, load_config  # noqa: E402
from src.models.vlm import Choice, Choices, Content, Generation  # noqa: E402
from src.runner import run_method, select_samples  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {  # name of the runs -> model, provider, how many probabilities it returns, requests per minute, extra fields
    "api72b": ("qwen/qwen2.5-vl-72b-instruct", "Parasail", 20, None, {}),
    "qwen4max": ("qwen/qwen4-max", "Alibaba", 5, 18, {"reasoning": {"enabled": False}}),  # no reasoning, like the others; 20 per minute are allowed
    "qwen435b": ("qwen/qwen4-35b-a3b", "coreweave/bf16", 20, None, {"reasoning": {"enabled": False}}),
}
PARALLEL, TRIES = 12, 6     # requests at the same time, attempts per request
DATASETS = {  # the same questions as in the report; of NExT-GQA only 200
    "nextgqa": {"split": "test", "n": 200, "within": 1500},
    "deveqa": {"split": "test", "n": 300, "within": None},
    "lvbench": {"split": "test", "n": 201, "within": None},    # parts of 5 minutes
    "lvbench15": {"split": "test", "n": 201, "within": None},  # the same questions, parts of 15 minutes
    "lvbench30": {"split": "test", "n": 201, "within": None},  # and of 30 minutes
}
WORKERS = 3                 # questions at the same time
PARTS = ROOT / "results" / "runs" / "api_parts"


class CostLimit(RuntimeError):
    """The run has spent as much as it was allowed to."""


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and sys.platform == "win32":  # a variable that was added after this program's parent had started
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as folder:
                key = winreg.QueryValueEx(folder, "OPENROUTER_API_KEY")[0]
        except FileNotFoundError:
            pass
    if not key:
        raise SystemExit("Set the environment variable OPENROUTER_API_KEY first.")
    return key.strip()


def to_parts(content: Content) -> list[dict]:
    """Texts and images in the format of the API."""
    parts = []
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
        else:
            data = io.BytesIO()
            item.convert("RGB").save(data, "JPEG", quality=95)
            url = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def label_probabilities(top: list[dict], labels: list[str]) -> tuple[list[float], float]:
    """Probabilities of the labels (sum 1), and how much of the whole probability the labels have together."""
    found = {}
    for entry in top:
        found.setdefault(entry["token"], math.exp(entry["logprob"]))
    floor = min(math.exp(entry["logprob"]) for entry in top)
    values = [found.get(label, floor) for label in labels]
    return [v / sum(values) for v in values], sum(found.get(label, 0.0) for label in labels)


class ApiVLM:
    """The three calls of src/models/vlm.py over the API."""

    def __init__(self, max_new_tokens: int, max_cost: float, model: str = "api72b"):
        self.model, self.provider, self.top, self.per_minute, self.extra = MODELS[model]
        self.max_new_tokens, self.max_cost = max_new_tokens, max_cost
        self.cost, self.requests, self.label_mass, self.lock = 0.0, 0, [], threading.Lock()
        self.next_request = 0.0
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key()}"
        self.pool = ThreadPoolExecutor(PARALLEL)

    def _wait(self) -> None:
        """Keeps the requests of all threads below the limit of the provider."""
        if self.per_minute:
            with self.lock:
                start = max(time.monotonic(), self.next_request)
                self.next_request = start + 60 / self.per_minute
            time.sleep(max(0.0, start - time.monotonic()))

    def _ask(self, parts: list[dict], **options) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": parts}], "temperature": 0,
                "provider": {"order": [self.provider], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny"},
                "usage": {"include": True}, **self.extra, **options}
        for attempt in range(TRIES):
            if self.cost >= self.max_cost:
                raise CostLimit(f"stopped at {self.cost:.3f} dollars")
            self._wait()
            problem = "no answer"
            try:
                answer = self.session.post(URL, json=body, timeout=180)
                reply = answer.json()
                if answer.ok and reply.get("choices") and not reply["choices"][0].get("error"):
                    with self.lock:
                        self.cost += reply["usage"].get("cost") or 0.0
                        self.requests += 1
                    return reply
                problem = f"{answer.status_code} {str(reply.get('error') or reply)[:300]}"
                if answer.status_code in (400, 401, 402, 403, 404):
                    break  # trying again does not help
            except (requests.RequestException, ValueError) as error:
                problem = type(error).__name__
            time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenRouter: {problem}")

    def generate(self, content: Content) -> Generation:
        reply = self._ask(to_parts(content), max_tokens=self.max_new_tokens)
        return Generation(reply["choices"][0]["message"]["content"] or "", reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"])

    def _choose(self, parts: list[dict], labels: list[str]) -> Choice:
        for _ in range(4):  # once in many thousand requests an answer comes without probabilities: ask again
            reply = self._ask(parts, max_tokens=1, logprobs=True, top_logprobs=self.top)
            tokens = (reply["choices"][0].get("logprobs") or {}).get("content")
            if tokens and tokens[0].get("top_logprobs"):
                break
        else:
            raise RuntimeError("the API returned no probabilities")
        probs, mass = label_probabilities(tokens[0]["top_logprobs"], labels)
        with self.lock:
            self.label_mass.append(mass)
        return Choice(probs, reply["usage"]["prompt_tokens"])

    def choose(self, content: Content, labels: list[str]) -> Choice:
        return self._choose(to_parts(content), labels)

    def choose_many(self, images: Content, questions: list[str], labels: list[str]) -> Choices:
        """Every question is a request of its own and sends the images again, so all of them count as input."""
        images = to_parts(images)
        choices = list(self.pool.map(lambda q: self._choose([*images, {"type": "text", "text": q}], labels), questions))
        return Choices([c.probs for c in choices], sum(c.input_tokens for c in choices), len(choices))


def config(model: str = "api72b", dataset: str = "nextgqa") -> dict:
    cfg = load_config()
    cfg["data"].update(dataset=dataset, qtypes=None, **DATASETS[dataset])
    cfg["model"].update(backend=model, name=MODELS[model][0], revision=MODELS[model][1])
    return cfg


def questions(cfg: dict) -> list:
    """The questions in a random but fixed order, so that the first ones are a random sample too."""
    samples = sorted(select_samples(cfg), key=lambda s: s.qid)
    return [samples[i] for i in np.random.default_rng(cfg["seed"]).permutation(len(samples))]


def run_parallel(method: str, samples: list, vlm: ApiVLM, cfg: dict) -> list[dict]:
    """Question i always belongs to part i % WORKERS, which has its own files, so an interrupted run can continue."""
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run_method, method, samples[k::WORKERS], vlm, None, cfg, None, PARTS / str(k)) for k in range(WORKERS)]
    return [record for job in jobs for record in job.result()[1]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--max-cost", type=float, default=1.0, help="dollars, for this call of the script")
    p.add_argument("--model", choices=MODELS, default="api72b")
    p.add_argument("--dataset", choices=DATASETS, default="nextgqa", help="deveqa has videos of about 3 minutes")
    a = p.parse_args()
    cfg = config(a.model, a.dataset)
    samples = questions(cfg)[:1 if a.check else a.n]
    vlm = ApiVLM(cfg["model"]["max_new_tokens"], a.max_cost, a.model)
    if a.check:
        from src.agent.scan import SUPPORTS
        from src.video.frames import Video, uniform_times
        s = samples[0]
        with Video(s.video_path, cfg["model"]["frame_size"]) as video:
            images = [video.frame(t) for t in uniform_times(0, video.duration, 3)]
        print("frame size", images[0].size)
        result = vlm.choose_many(images, [SUPPORTS.format(what=o, question=s.question) for o in s.options], ["Yes", "No"])
        print("P(yes)", [round(x[0], 4) for x in result.probs], "tokens", result.input_tokens)
    else:
        for method in ("baseline", "adaptive"):
            before = vlm.cost, vlm.requests
            records = run_parallel(method, samples, vlm, cfg)
            print(method, len(records), "questions")
            print(f"  {vlm.cost - before[0]:.4f} dollars, {vlm.requests - before[1]} requests in this call; seconds per question",
                  round(sum(r["total_seconds"] for r in records) / len(records), 1))
    mass = vlm.label_mass
    print(f"cost {vlm.cost:.4f} dollars, {vlm.requests} requests; probability on the labels: lowest {min(mass):.3f}, mean {sum(mass) / len(mass):.3f}" if mass
          else f"cost {vlm.cost:.4f} dollars")


if __name__ == "__main__":
    main()
