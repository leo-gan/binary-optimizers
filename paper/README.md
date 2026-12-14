# Paper Build & Reproducibility (`paper/`)

This directory contains the arXiv LaTeX manuscript, BibTeX bibliography, figure
generation script, and automated consistency checker for:

> **Second-Moment Error Diffusion: Latent-Free 1.60-Bit Ternary Training at 2.24 Bytes per Linear Parameter under Measured Peak PyTorch Memory**  
> Leonid Ganeline

## Files
- `main.tex` — arXiv-ready LaTeX manuscript (standard TeXLive packages only)
- `references.bib` — BibTeX entries
- `make_figures.py` — Generates `paper/figures/*.{pdf,png}` directly from `results/` JSONs (`v0_16`, `v0_17`, `v0_19`, `v0_20`)
- `check_paper.py` — Automated verification of LaTeX syntax, BibTeX keys, labels, figures, and exact JSON numerical consistency
- `figures/` — Generated PDF (vector) and 300-DPI PNG figures
- `arxiv_submission.tar.gz` — Clean arXiv source bundle (`main.tex`, `main.bbl`, `references.bib`, `figures/*.pdf`)

## Regenerate Figures & Verify
```bash
.venv/bin/python paper/make_figures.py
.venv/bin/python paper/check_paper.py
```

## Compile PDF (Overleaf / TeXLive)
```bash
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```
