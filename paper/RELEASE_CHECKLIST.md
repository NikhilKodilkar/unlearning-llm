# arXiv / alphaXiv readiness checklist

## Bundle present

- [x] `paper/main.tex`
- [x] `paper/references.bib`
- [x] `paper/figures/fig1_trajectories.pdf`
- [x] `paper/figures/fig2_pareto.pdf`
- [ ] `paper/main.pdf` — **not built here** (`pdflatex` / `tectonic` not on PATH; compile locally)
- [x] Author block: Nikhil M. Kodilkar; Independent Researcher, Alpharetta, GA, USA; `nikhil@ltmd.co`
- [x] GitHub URL from `git remote`: `https://github.com/NikhilKodilkar/unlearning-llm`
- [x] Section 2 Experimental Setup lists exact LoRA + token stats
- [x] All `\cite{...}` keys resolve in `references.bib`
- [x] No raw book prose under `paper/`

## Suggested venues

- arXiv categories: `cs.LG`, `cs.CL` (secondary `cs.CR` optional)
- alphaXiv: upload after local PDF compile + author metadata

## Pre-upload actions

1. Install MiKTeX or TeX Live; run `pdflatex` → `bibtex` → `pdflatex` ×2 in `paper/`.
2. Fix any missing citations / overfull boxes from the local log.
3. **Git history cleanup required** before treating the GitHub repo as public-safe: commit `672ff1a` still contains `data/forget.jsonl` with verbatim book text (removed later in `95831e9` but blobs remain reachable).
4. Confirm `.env` stays untracked; only `.env.example` ships.
5. Adapters remain gitignored (local only).
