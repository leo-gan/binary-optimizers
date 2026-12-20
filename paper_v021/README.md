# Unified-1B Paper

LaTeX source, figures, and reproducibility checks for **"Unified-1B: Training Ternary Language Models with 1.03 Bytes per Linear Parameter"** by Leonid Ganeline.

## Contents

- `main.tex` — Manuscript source
- `references.bib` — Primary-source-verified BibTeX bibliography
- `make_figures.py` — Reproduces `figures/fig1` through `figures/fig4` from `results/v0_21_nextgen_ternary/` (`tier1/`, `tier2/`) and `results/` baselines
- `check_paper.py` — Validates pure ASCII, absence of stray backticks/internal jargon, BibTeX/label completeness, figure assets, and exact metric correspondence against Tier-1 and Tier-2 JSON artifacts
- `figures/` — Vector PDF and 300-DPI PNG figures (`fig1_vram_speed_pareto`, `fig2_training_dynamics`, `fig3_width_scaling`, `fig4_sparse24_inference`)

## Reproducing Figures, Verification, and PDF

```bash
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python paper_v021/make_figures.py
.venv/bin/python paper_v021/check_paper.py
cd paper_v021
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
