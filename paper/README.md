# IEEEtran Manuscript & Automated Results (`paper/`)

> **Status:** Pending (Phase 4)

This directory will host the English **IEEEtran** conference/journal manuscript evolving the preliminary CONTECC study, along with automated data visualization scripts:

- `main.tex` and `references.bib` — IEEEtran paper with verified peer-reviewed citations;
- `results/` — real CSV and JSON outputs exported from Colab evaluations and real smartphone/desktop PWA benchmarks (`mobile_benchmark_*.json`);
- `figures/` — publication-ready PDF/PNG plots generated programmatically from `results/`;
- `tables/` — LaTeX tables generated programmatically from `results/`;
- `scripts/generate_paper_assets.py` — deterministic script that generates all paper figures and tables strictly from real CSV/JSON data (never fabricated numbers).
