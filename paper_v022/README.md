# Part III Manuscript: Iso-VRAM Ternary Scaling (`paper_v022/`)

Publication source for *Iso-VRAM Ternary Scaling: Breaking the QAT Memory Wall with 1-Byte Unified Pretraining* by Leonid Ganeline.

## Contents
- `main.tex` — LaTeX manuscript (pure ASCII, zero placeholders).
- `references.bib` — Complete BibTeX bibliography (all entries cited).
- `main.bbl` / `main.pdf` — Compiled bibliography and PDF.
- `ABSTRACTS.md` — Trilogy abstracts reference (Parts I, II, and III).
- `make_figures.py` — Regenerates `figures/*.{pdf,png}` directly from `results/v0_22_iso_vram/`.
- `check_paper.py` — Verifies ASCII purity, jargon exclusion, BibTeX/cross-ref alignment, figures, and exact JSON-to-LaTeX numbers.

## Rebuild & Verify
```bash
# 1. Regenerate figures from results/v0_22_iso_vram/
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python paper_v022/make_figures.py

# 2. Compile PDF with TinyTeX
cd paper_v022
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
cd ..

# 3. Verify consistency against JSON artifacts
.venv/bin/python paper_v022/check_paper.py

# 4. Build arXiv source tarball
tar -czf paper_v022/arxiv_submission.tar.gz -C paper_v022 main.tex main.bbl references.bib figures/fig1_vram_capacity_frontier.pdf figures/fig2_iso_vram_scaling_enwik8.pdf figures/fig3_schedule_and_microbatch.pdf figures/fig4_fineweb_32k_bpe.pdf
```
