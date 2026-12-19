# mcs-articles

Central archive of research articles, mathematical formulations, and reproducible benchmarks for the **Minimum Context Signals (MCS)** decision discipline (**DATA S2 — Independent Research Laboratory**).

**Author:** Augusto Machado ([ORCID: 0009-0005-7362-9672](https://orcid.org/0009-0005-7362-9672))

## Research Trajectory

| Year | Title                                                                                                                                     | Article                                                                                                                                                                                                                                                                                                           | Experiments                                | DOI (Zenodo)                                                   |
| :--- | :---------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------- | :------------------------------------------------------------- |
| 2026 | _Minimum Context Signals in Real-Time Transit Control: Mathematical Formulation and Operational Architecture for Subway Line Dispatching_ | [LaTeX](2026/minimum_context_signals_in_real_time_transit_control_mathematical_formulation_and_operational_architecture_for_subway_line_dispatching.tex) · [PDF](2026/minimum_context_signals_in_real_time_transit_control_mathematical_formulation_and_operational_architecture_for_subway_line_dispatching.pdf) | [Line 1-Azul Simulator](2026/experiments/) | [10.5281/zenodo.25430308](https://zenodo.org/records/25430308) |

## Reproducibility & CI

- **LaTeX CI:** Every push and pull request runs `chktex` and compiles all root `.tex` documents via [test.yml](.github/workflows/test.yml) (`pdflatex`, `xelatex`, or `lualatex`).
- **Releases:** Pushing a `v*.*.*` tag compiles all articles and attaches the generated PDFs to the GitHub Release via [release.yml](.github/workflows/release.yml).
- **Local Experiments:** To reproduce the São Paulo Metro Line 1-Azul 30-seed Monte Carlo benchmark:
  ```bash
  python3 2026/experiments/simulate_mcs_linha1.py
  ```
