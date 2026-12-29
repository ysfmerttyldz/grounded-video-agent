# Report

ICLR 2027 style, **6 pages maximum excluding references**. `iclr2027_conference.*`, `fancyhdr.sty`, `natbib.sty` and `math_commands.tex` are the unmodified official files; do not edit them.

```bash
cd report
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

- `supplement.pdf` has the pseudocode, the prompts and all settings.
- `report.pdf` is the compiled report. Copy `main.pdf` over it after every change.
- `tables/tab_search*.tex` and `tables/numbers.tex` are written by `scripts/make_search_tables.py`, and the three figures by `scripts/make_search_figures.py`. Do not type result numbers by hand.
- For Overleaf, upload the whole `report/` folder.
