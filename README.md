# Project Rosetta (`oneiros-rosetta`)

**Linear Cross-Architecture Activation Steering: Receiver Sensitivity, Bandwidth Limits, and Coded Latent Channels**

- **Preprint PDF:** [`paper/paper.pdf`](paper/paper.pdf)
- **Companion Study (Paper #1):** [Oneiros Steering Atlas (`10.5281/zenodo.24988415`)](https://doi.org/10.5281/zenodo.24988415)

## Overview

This repository archives the compiled preprint PDF, LaTeX source, 300-DPI vector/raster figures, every raw JSON summary and full generation transcript collected across all pilot and production runs (`rosetta_v1` through `rosetta_r2_gauntlet`), fitted cross-architecture translation maps (`stage2_rosetta_maps.pt`), reproduction scripts, and SHA-256 checksums (`MANIFEST.json`) for **Project Rosetta**.

## Evaluated Models (7 Checkpoints · 5 Paradigms · 3 Residual Widths)

- **Pure Mamba-1 SSM (0% Attention):** `tiiuae/falcon-mamba-7b-instruct` (4096-D)
- **Gated DeltaNet Hybrid:** `Crow-4B` (2560-D)
- **Dense GQA Transformer:** `NousResearch/Hermes-3-Llama-3.1-8B` (4096-D)
- **64-Expert Sparse MoE:** `allenai/OLMoE-1B-7B-0125-Instruct` (2048-D)
- **Zero-Sink Pure Softmax Attention (Post-Norm + QK-Norm):** `allenai/OLMo-2-1124-7B-Instruct` (4096-D)
- **Gated-Convolution MoE:** `LiquidAI/LFM2-8B-A1B` (2048-D)
- **ReLU² Dense Transformer:** `arcee-ai/AFM-4.5B` (2560-D)

## Repository Structure

```text
oneiros-rosetta/
├── paper/
│   ├── paper.pdf                    # Compiled v1.0 preprint PDF
│   ├── paper.tex                    # Exact Overleaf LaTeX source
│   └── references.bib               # BibTeX bibliography (incl. Paper #1 DOI)
├── figures/                         # 6 publication figures (PDF/PNG/SVG) + rosetta_stats_report.md
├── data/
│   ├── rosetta_v1/                  # Initial Mamba <-> Hermes pilot summary & transcripts
│   ├── rosetta_v2/                  # 1,500-anchor pilot summary & transcripts
│   ├── rosetta_v3/                  # Full 4x4 matrix summary, transcripts & stage2_rosetta_maps.pt
│   ├── rosetta_r2_mechanisms/       # OLMo-2 scalpel, Hermes PCA, OLMoE sweep, SVD, N-scaling, 3-species relay
│   └── rosetta_r2_gauntlet/         # Zero-leakage gauntlet, Protocols A/B/C1/C2/C3, Hamming fix, collapse readout
├── scripts/                         # Oneiros Loom harness, benchmark scripts & figure plotter
├── MANIFEST.json                    # File sizes and SHA-256 checksums for every archived artifact
├── CITATION.cff                     # Citation metadata
└── LICENSE                          # MIT License
```

## Citation

If you use this study, code, or archived transcripts, please cite this repository and the companion Oneiros Steering Atlas (`https://doi.org/10.5281/zenodo.24988415`).
