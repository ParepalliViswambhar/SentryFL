# SentryFL Research Documentation & Paper Artifacts

This directory consolidates SentryFL's research paper sources, figures, experiment reproduction scripts, project reports, and validation protocols.

## Structure

- **`paper/`**
  - `sentryfl_paper.tex` / `sentryfl_paper.pdf`: Research paper manuscript source and compiled PDF
  - `references.bib`: BibTeX bibliography
  - `figures/`: Publication-grade diagrams and empirical plots (`fig1`–`fig10` in `.pdf` and `.png`)
- **`scripts/`**
  - `run_paper_experiments.py`: Executes paper evaluation suites (`e1a`, `e1b`, `e2`, `e34`, `e5`, `e6`, `e7`) into `results/paper_experiments/`
  - `generate_architecture_diagrams.py`: Generates system architecture & mechanism diagrams (`fig1`, `fig2`)
  - `generate_paper_plots.py`: Generates empirical evaluation plots (`fig3`–`fig10`) from `results/paper_experiments/all_results.json`
  - `run_privacy_evaluation.py`: Compares DP accountants and generates leakage-free MIA reports
  - `run_v2_experiments.py`: Executes SentryFL v2 efficient-private adaptation benchmarks (E1–E4)
  - `reproduce_experiments.py`: Sets up baseline, privacy, ADMS, and scaling experiment configs
- **`reports/`**
  - `SentryFL_Project_Stage_1_Report.docx`: Stage 1 project report document
  - `make_report_doc.py`: Generator script for the Stage 1 DOCX report
- **Research Protocol & Benchmark Docs**
  - [`RESEARCH_VALIDATION.md`](RESEARCH_VALIDATION.md): Evidence policy, dataset/privacy/MIA/communication/scaling protocols
  - [`EXPECTED_RESULTS.md`](EXPECTED_RESULTS.md): Reference benchmark performance numbers
  - [`PAPER_GAP_ANALYSIS.md`](PAPER_GAP_ANALYSIS.md): Comparison against PeFAD and proposal requirements
