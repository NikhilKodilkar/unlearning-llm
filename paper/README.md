# Paper bundle

ArXiv-oriented sources for *Empirical Limits of Post-Hoc Unlearning in LLMs*.

**Repository:** https://github.com/NikhilKodilkar/unlearning-llm

## Files

| Path | Role |
|------|------|
| `main.tex` | Paper body (`pdflatex` + `bibtex`) |
| `references.bib` | Bibliography |
| `figures/fig1_trajectories.pdf` | Step trajectories (Runs 2/4/5/6) |
| `figures/fig2_pareto.pdf` | Privacy–utility trade-off |
| `scripts/make_figures.py` | Regenerates figures from repo metric JSONs |
| `data/` | Numeric extracts (no book text) |

## Build (when TeX is installed)

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or: `latexmk -pdf main.tex`

This environment currently has **no** `pdflatex`/`tectonic` on `PATH`; compile locally before arXiv upload.

## Copyright

© 2026 Nikhil M. Kodilkar. All rights reserved. See [`../COPYRIGHT.md`](../COPYRIGHT.md). This paper bundle may not be used or redistributed without prior written consent.

## IP note (forget corpus)

Do not paste copyrighted forget passages into TeX, figures, or captions.
