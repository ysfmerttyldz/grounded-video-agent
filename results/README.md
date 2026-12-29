# Results

**The final results of the report are in [`raw/final`](raw/final).** There is one file per model and dataset with one line per question: the true answer and evidence, and the answer and the segment of every method. `index.json` shows which runs are complete, and `api_cost.json` has the prices from the real API bills. The files are written by `scripts/export_results.py`, and the notebook reads only them.

| Key in a line | Method |
|---|---|
| `single` | single pass, 32 frames |
| `even` | evenly spread looks, the baseline with nearly the same number of images |
| `scan`, `search` | the search agent, stopped after its scan or after its search |
| `agent` | the complete search agent |
| `cost` | images, calls, tokens and seconds, where they were measured |

## Raw records

`raw/` has the records of the 7B model and of the search agent, and `runs/api_parts/` has the single passes and first looks of the 35B model over the API. `preds.jsonl` and `traces.jsonl` contain the answers and every step of a run. `scripts/make_search_tables.py` computes all tables of the report from these files. Videos are not included.
