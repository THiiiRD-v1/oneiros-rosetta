# Oneiros Rosetta

### Linear Cross-Architecture Activation Steering: Receiver Sensitivity, Bandwidth Limits, and Coded Latent Channels

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(v1.1.0)-b31b1b.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25105746-steelblue.svg)](https://doi.org/10.5281/zenodo.25105746)
[![Distributed Authorship](https://img.shields.io/badge/Methodology-Distributed%20Authorship-darkgoldenrod.svg)](https://doi.org/10.5281/zenodo.25142369)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-7%20(1B--8B)-2563eb.svg)](#1-scope--experimental-protocol)
[![Paradigms](https://img.shields.io/badge/Paradigms-5%20Architectures%20%C2%B7%203%20Widths-059669.svg)](#1-scope--experimental-protocol)
[![Runtime](https://img.shields.io/badge/Runtime-Oneiros%20Loom%20v5.6.7-39FF14.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![Public Briefing](https://img.shields.io/badge/Public%20Briefing-Plain--English%20Guide-darkblue.svg)](https://doi.org/10.5281/zenodo.25313890)
[![Paper 1: Atlas](https://img.shields.io/badge/Paper%201-Oneiros%20Atlas-7E22CE.svg)](https://doi.org/10.5281/zenodo.24988414)
[![Paper 3: Firewall](https://img.shields.io/badge/Paper%203-Oneiros%20Firewall-581C87.svg)](https://doi.org/10.5281/zenodo.25144434)
[![Paper 4: Polygraph](https://img.shields.io/badge/Paper%204-Oneiros%20Polygraph-3B0764.svg)](https://doi.org/10.5281/zenodo.25249529)
[![Paper 5: Neuralese](https://img.shields.io/badge/Paper%205-Oneiros%20Neuralese-240046.svg)](https://doi.org/10.5281/zenodo.25513245)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper & Data: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-chocolate.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Joseph B. Tufano** (`THiiiRD-v1`) · Independent Research — Oneiros Loom Mechanistic Interpretability Study · December 2026
> > **New to the Oneiros Quartet? Start Here:** Read the 8-page plain-English synthesis — ***[Inside the Oneiros Loom: How AI Models Think, Break, and Lie](https://doi.org/10.5281/zenodo.25313890)*** (Zenodo Report DOI `10.5281/zenodo.25313890`) — summarizing all four empirical studies, real verbatim transcripts, and honest limitations without the LaTeX wall.

*Companion study to **Paper 1** ([Oneiros Atlas](https://doi.org/10.5281/zenodo.24988414)), built on frozen [`oneiros-loom`](https://github.com/THiiiRD-v1/oneiros-loom) v5.6.7. Complete 196 MB archive (including all raw `.pt` activation tensors & fitted linear maps): [**Release `v1.0.0`**](https://github.com/THiiiRD-v1/oneiros-rosetta/releases/tag/v1.0.0) · [**Zenodo `10.5281/zenodo.25105746`**](https://doi.org/10.5281/zenodo.25105746).*

---

## Hero Figure: 4×4 Cross-Paradigm Causal Transfer & Domain Gap

![Project Rosetta 4x4 Causal Transfer Matrix and Post-Hoc to Generation-Time Domain Gap](figures/fig1_rosetta_matrix_domain_wall.png)
*Figure 1: (A) Full 4×4 zero-text causal transfer matrix across four architectural paradigms and three hidden dimensions (2048, 2560, 4096; n = 20 unseen concepts, chance = 5% Top-1). All 12/12 directed cross-architecture pairs reach statistical significance (p ≤ 2.57×10⁻³), while all 12/12 negative controls register 0/20 literal stem hits. (B) Adding 299 native generation-time anchors bridges the post-hoc reading-to-generation domain gap across all 12 alien pairs (+22.5 pts mean Top-1, 36.3% → 58.8%).*

---

## Executive Summary: Six Empirical Findings & Explicit Failure Boundaries

1. **Post-Hoc to Generation-Time Domain Gap & 4×4 Causal Transfer (Fig. 1):**
   - Linear maps fitted solely on static post-hoc reading activations (1,500 anchors) align poorly with unseen generation-time steering states (mean cosine `0.438–0.600`) and average `36.3%` live alien Top-1 across 12 directed cross-architecture pairs.
   - Incorporating 299 native generation-time anchors via weighted dual ridge regression lifts unseen alignment to `0.773–0.831` and mean live Top-1 to **`58.8%` (`+22.5` pts)**, with **`12/12`** cross-architecture links significant (`p ≤ 2.57×10⁻³` Top-1; `p ≤ 3.86×10⁻⁵` Top-3) and **`12/12`** controls (`null`, `rand_ortho`, `shuf_rosetta`) at chance (`0/20` literal stem hits).
   - `Crow-4B (2560-D Gated DeltaNet) → Falcon-Mamba-7B (4096-D Pure SSM)` matches Mamba's same-brain steering ceiling (**`95%` Top-1**, `13/20` literal hits, `2.40×` PPL, `p = 3.63×10⁻²⁴`).

2. **Two-Factor Receiver Asymmetry: Zero-Sink Geometry vs. Off-Manifold Denoising (Fig. 2):**
   - Pure softmax-attention **`OLMo-2-7B`** (Token-0 sink `0.28×` via Post-Norm + QK-Norm, zero recurrence) gains **`+20.0` pts** in mean alien Top-1 over high-sink `Hermes-3` (`66.7%` vs. `46.7%`) and **matches `Mamba-1` and `Crow-4B` at `90.0%` Top-3**, proving zero-sink geometry unlocks alien semantic reception without recurrence.
   - Because `OLMo-2` amplifies off-manifold noise (`2.42×` O/T inversion), its residual translation error incurs a **`9.95×` PPL tax** versus `2.90×` (`Mamba-1`) and `2.89×` (`Crow-4B`), where recurrent state updates damp off-manifold noise on step 1.
   - **Controls sealed:** Top-*k* PCA subspace denoising on `Hermes-3` fails to rescue reception (`30%–45%` Top-1), and sweeping `OLMoE`'s diagonal `α` (`0.95 → 1.50`) restores same-brain control (`70%` Top-1 / `90%` Top-3, `10/20` literal) across a steep 64-expert router threshold (`α = 1.20 → 1.35`).

3. **Low-Rank Subspace Bottleneck, Sample Efficiency & 3-Species Relay (Fig. 3):**
   - Exact SVD truncation of the `4096 ↔ 2560` linear map opens live causal transfer at rank **`k = 16–32`** (`0.4%–0.8%` of 4096 dimensions) and saturates near **`k = 128`** (`3.1%` width; `75%` Top-1 / `90%` Top-3 at `2.47×` PPL).
   - With zero post-hoc sentences, **`N = 25`** shared generation-time concepts open a statistically significant channel (`25%` Top-1 / `50%` Top-3, `p = 2.57×10⁻³`), with a sharp transition between `N = 50` (`30%`) and `N = 100` (`65% / 75%`).
   - Chaining two translations through an intervening alien model with **100% of intermediate text discarded** preserves signal across three architectures and three widths: `Hermes (4096) → Crow (2560) → Mamba (4096)` hits **`55%` Top-1 / `85%` Top-3** (`p = 7.10×10⁻¹²`), and `OLMoE (2048) → Crow (2560) → Mamba (4096)` hits **`45% / 60%`** (`p = 1.98×10⁻⁷`), vs. `10% / 15%` (NS) shuffled.

4. **Zero-Leakage Generalization & Compositional Limits (Fig. 4):**
   - After programmatically stripping every overlapping concept stem (`1,477/1,500` post-hoc and `285/299` generation-time anchors retained, **`0` leaks**), `Crow → Mamba` transfers cleanly across 5×5 fine-grained siblings (`68.0%` global Top-1, **`72.0%` within-5-sibling**, `p = 2.91×10⁻⁸`), 20 abstract concepts (`45.0%` Top-1 / `80.0%` Top-3, `7/20` verbatim: *entropy, inflation, gravity, photosynthesis, empathy, justice, paradox*), and out-of-domain Breaking News and Riddle prompts (both **`65.0% / 85.0%`**).
   - **Honest compositional limit:** Linearly summing two concepts (`0.5 v_A + 0.5 v_B`) exhibits winner-take-all basin capture under greedy decoding (`12/15` pairs place at least one target at Rank 1, but only `4/15` place both in Top-3 and `0/15` emit both literal stems).

5. **The Native Symbolic Cliff & Coded Latent Channels (Fig. 5):**
   - Uncoded single-vector transfer fails completely on multi-fact dispatches (`0/13` keywords, `0/11` exact numbers), raw digits `0–9` (`1/10`, NS), and raw binary symbols `0/1` (`10/20`, `50.0%`, NS), showing the native linear manifold is semantic rather than exact-symbolic.
   - Modulating maximally orthogonal semantic carriers (`0 = submarine`, `1 = cactus`) transmits **`"42@84!"`** across **`84/84` consecutive live bits (`0.00%` BER)** from Crow (2560-D) to Mamba (4096-D)—verified identically by both frozen BGE and a zero-embedder regex keyword decoder.
   - Packing 4 bits/thought with block-interleaved **Hamming(7,4)** FEC over 49 live thoughts actively repairs **12 codewords** on `"MEET 42 @ 1984"` (`4.46% → 2.68%` data BER, `85.7%` exact chars vs. `50.89%` BER / `0%` chars shuffled), while parallel superposition yields **`0.66` effective Shannon bits/vector** at `m = 4` (`73.4%` per-bit acc, `p = 1.13×10⁻⁴`).

6. **Event-Horizon Forensics & Cross-Species Collapse Double Dissociation (Fig. 6):**
   - On **`LFM2-8B` (Conv-MoE)**, surface perplexity explodes to `86.0×–216.4×` while `[MASK]`-redacted text remains `100%` decodable, and `Pure Mamba-1` recovers LFM2's `86×`-collapsed state with **zero Top-1 loss (`58.3%`, `5/12` literal, `p = 1.52×10⁻⁵`)** and `33.3%` Top-1 / `75.0%` Top-3 (`p = 0.0138`) at `102.7×` collapse—exceeding LFM2's own self-resurrection (`16.7%`, NS).
   - On **`AFM-4.5B` (ReLU²)**, the exact opposite occurs: lucid transfer into Mamba starts higher (`83.3%` Top-1, `p = 9.11×10⁻¹⁰`), yet deep collapse occurs at deceptively low perplexity (`2.1×–5.0×`) and erases concept identity (`16.7%` Top-1, `0/12` literal, NS, with `7/12` unrelated concepts collapsing onto a single `"Bison"` attractor).

---

## Headline Results at a Glance

### Two-Factor Receiver Sensitivity (Five Target Architectures)

| Receiver Architecture | Sequence Mixer | Token-0 Sink | Off-Manifold Profile | Same-Brain Ceiling | Mean Alien Top-1 / Top-3 | Mean Alien LitHit | Mean Alien PPL |
|---|---|---:|---|---:|---:|---:|---:|
| **Pure Mamba-1 (4096-D)** | 100% Recurrent SSM | `0.70×` (Zero) | Denoiser (`3.16×` T/O) | 95% / 95% (`1.9×`) | **85.0% / 90.0%** | **51.7%** | **2.90×** |
| **Gated DeltaNet (2560-D)** | Recurrent Linear + Attn | `0.87×` (Zero) | Denoiser (`1.68×` T/O) | 95% / 95% (`2.6×`) | **75.0% / 90.0%** | **38.3%** | **2.89×** |
| **OLMo-2-7B (4096-D)** | 100% Softmax Attn | `0.28×` (Zero) | Inverter (`2.42×` O/T) | 95% / 100% (`5.0×`) | **66.7% / 90.0%** | **30.0%** | 9.95× |
| **Dense Hermes-3 (4096-D)** | 100% Softmax Attn | `27.6×` (High) | Denoiser (`2.63×` T/O) | 90% / 90% (`4.1×`) | 46.7% / 75.0% | 11.7% | 6.61× |
| **64-Expert OLMoE (2048-D)** | Softmax + 64-MoE | `43.0×` (High) | Denoiser (`2.85×` T/O) | 70% / 90% (`9.1×`) | 28.3% / 55.0% | 6.7% | 4.90× |

### Coded Latent Channel Ladder (`Crow 2560-D → Mamba 4096-D`, Zero Anchor Leaks)

| Protocol / Channel Arm | Payload | Uncoded / Raw Result | Coded / FEC Result | Exact Match / Status |
|---|---|---|---|---|
| **Proto A:** Single-Shot Dispatches | 5 multi-fact msgs | `0/13` keywords · `0/11` exact numbers | — | Native symbolic cliff |
| **Proto B2:** Raw Digits `0–9` | 10 single digits | `1/10` (`10.0%`, `p = 0.651`, NS) | — | Chance (`10%`) |
| **Proto C1:** Raw `0/1` (No Carriers) | 20 binary trials | `10/20` (`50.0%`, `p = 0.588`, NS) | — | Coin flip (`50%`) |
| **Proto C2:** Shuffled Control (4-bit) | `MEET 42 @ 1984` | `50.00%` BER (`??i9p?,?0v??@b`) | `50.89%` BER (`0/14` chars) | Noise floor |
| **Proto C2:** 4-Bit Interleaved Nibble | `MEET 42 @ 1984` | `4.46%` BER (`MMUT 42 @ 1(8<`) | **`2.68%` BER (`12` Hamming fixes)** | `97.32%` bits · `12/14` chars |
| **Proto C2:** Orthogonal Polar Binary | `42@84!` (`84` bits) | **`0.00%` BER (`42@84!`)** | **`0.00%` BER (`84/84` BGE & KW)** | **100% lossless (Zero-Emb verified)** |

---

<details>
<summary><b>Click to View All Additional Publication Figures (Figures 2–6)</b></summary>

#### Figure 2: Causal Dissection of Receiver Sensitivity
![Receiver Sensitivity Dissection](figures/fig2_universal_receiver_law.png)

#### Figure 3: Shared Subspace Width, Sample Efficiency & 3-Species Relay
![Capacity and Multi-Hop Relay](figures/fig3_capacity_and_multihop.png)

#### Figure 4: Zero-Leakage Hard Generalization Gauntlet & Compositional Limits
![Hard Generalization Gauntlet](figures/fig4_hard_gauntlet.png)

#### Figure 5: The Binary Rosetta Modem & Parallel Superposition
![Shannon Modem and FEC](figures/fig5_shannon_modem.png)

#### Figure 6: Event-Horizon Forensics & Cross-Species Collapse Readout
![Event-Horizon Forensics](figures/fig6_event_horizon_ghosts.png)

</details>

---

## 1. Scope & Experimental Protocol

All 7 open-weight checkpoints (`1B–8B` active/total parameters across 5 paradigms and 3 hidden widths: `2048`, `2560`, `4096`) were evaluated in **native unquantized `bfloat16`** on an NVIDIA A100-40GB GPU under four strict invariants:

- **Mode C Generation-Only Steering (`0.000000` prefill drift):** Hooks guard Step 0 (prompt prefill) and activate strictly during autoregressive decode steps (`t >= 1`).
- **Deterministic Greedy Decoding:** `temperature = 0.0`, `repetition_penalty = 1.0`, identical neutral runway prefix (`"This entry describes the following subject:"`), zero words passed between models.
- **Centered Semantic-Radius Scaling:** Every source vector is centered by subtracting that model's calibrated baseline mean vector, unit-normalized, linearly mapped via weighted dual ridge regression, and rescaled to the target model's centered semantic radius (`R_sem`).
- **Dual Scoring & Three Negative Controls:** Every arm is scored independently by frozen `BAAI/bge-small-en-v1.5` and zero-embedder literal stem matching against `null`, `rand_ortho`, and `shuf_rosetta` (anchor-permuted) controls, with programmatic regex zero-leakage auditing (`0` stem leaks) on the Round 2 gauntlet and modem suites.

---

## 2. Repository Layout & Complete Raw Tensor Archive

```text
oneiros-rosetta/
├── README.md                          # Project overview, headline findings & reproduction guide
├── CITATION.cff                       # One-click GitHub citation metadata (incl. Paper #2 DOI)
├── LICENSE                            # MIT License
├── MANIFEST.json                      # File sizes & SHA-256 checksums for the complete 77-file archive
├── paper/
│   ├── paper.pdf                      # Compiled v1.0 preprint PDF (19 pages)
│   ├── paper.tex                      # Exact Overleaf LaTeX source
│   └── references.bib                 # BibTeX bibliography (incl. Paper #1 DOI)
├── figures/
│   ├── fig1_rosetta_matrix_domain_wall.{pdf,png,svg}
│   ├── fig2_universal_receiver_law.{pdf,png,svg}
│   ├── fig3_capacity_and_multihop.{pdf,png,svg}
│   ├── fig4_hard_gauntlet.{pdf,png,svg}
│   ├── fig5_shannon_modem.{pdf,png,svg}
│   ├── fig6_event_horizon_ghosts.{pdf,png,svg}
│   └── rosetta_stats_report.md        # Machine-audited statistics report
├── data/
│   ├── rosetta_v1/                    # Initial Mamba <-> Hermes pilot summary & transcripts
│   ├── rosetta_v2/                    # 1,500-anchor pilot summary & transcripts
│   ├── rosetta_v3/                    # Full 4x4 matrix summary, transcripts & 1,500 anchors
│   ├── rosetta_r2_mechanisms/         # OLMo-2 scalpel, Hermes PCA, OLMoE sweep, SVD, N-scaling, 3-species relay
│   └── rosetta_r2_gauntlet/           # Zero-leakage gauntlet, Protocols A/B/C1/C2/C3, Hamming fix, collapse readout
└── scripts/
    ├── wake_loop_v5_4.py              # Frozen Oneiros Loom v5.6.7 multi-backbone steering harness
    ├── rosetta_v3_matrix.py           # Full 4x4 cross-paradigm matrix benchmark
    ├── rosetta_r2_mechanisms.py       # OLMo-2 scalpel, PCA denoising, OLMoE sweep, SVD, N-scaling & relay
    ├── rosetta_r2_gauntlet_modem.py   # Zero-leakage gauntlet, Protocols A/B/C1/C2/C3 & collapse forensics
    ├── rosetta_c2_hamming_fix.py      # Orthogonal polar binary (84/84) & interleaved Hamming(7,4) modem
    └── plot_rosetta_paper.py          # Regenerates all 6 publication figures (PDF/PNG/SVG) from JSON
```

> **Note on Raw PyTorch Tensors (`.pt`):** Five activation extraction bundles (`27–44 MB` each) exceed GitHub's 25 MB web-upload limit. To keep git clones lightweight while preserving 100% of collected artifacts, all 32 `.pt` tensors and fitted linear maps (`~191 MB`) are archived in **`oneiros-rosetta-v1.0-COMPLETE.zip`** on [**GitHub Release `v1.0.0`**](https://github.com/THiiiRD-v1/oneiros-rosetta/releases/tag/v1.0.0) and permanently on [**Zenodo (`10.5281/zenodo.25105747`)**](https://doi.org/10.5281/zenodo.25105747), verified by SHA-256 in `MANIFEST.json`.

---

## 3. Reproducing Figures & Benchmarks

### Regenerate All 6 Publication Figures Directly From Archived JSON Summaries (CPU, ~5 Seconds)

```bash
python scripts/plot_rosetta_paper.py --bench-dir data --out-dir figures
```

### Re-Run Full GPU Experiments From Scratch (NVIDIA A100-40GB, Native `bfloat16`)

```bash
# 1. Full 4x4 Cross-Paradigm Matrix (Mamba, Crow, Hermes, OLMoE)
python scripts/rosetta_v3_matrix.py

# 2. Mechanistic Dissection (OLMo-2 Scalpel, Hermes PCA, OLMoE Hysteresis, SVD, N-Scaling, 3-Species Relay)
python scripts/rosetta_r2_mechanisms.py

# 3. Zero-Leakage Hard Gauntlet, Bandwidth Ladder (Protocols A/B/C1/C2/C3) & Collapse Forensics
python scripts/rosetta_r2_gauntlet_modem.py

# 4. Orthogonal Polar Binary (84/84) & Block-Interleaved Hamming(7,4) Live Modem
python scripts/rosetta_c2_hamming_fix.py
```

---

## 4. Citation

If you use this preprint, codebase, or archived transcripts/tensors in your research, please cite:

```bibtex
@misc{tufano2026rosetta,
  author       = {Tufano, Joseph B.},
  title        = {Oneiros Rosetta: Linear Cross-Architecture Activation Steering: Receiver Sensitivity, Bandwidth Limits, and Coded Latent Channels},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.25105746},
  url          = {https://doi.org/10.5281/zenodo.25105746}
}
```

## The Oneiros Loom Series & Contact

* **Plain-English Briefing (Start Here):** [Inside the Oneiros Loom (`10.5281/zenodo.25313890`)](https://doi.org/10.5281/zenodo.25313890)
* **Runtime Engine:** [Oneiros Loom (`THiiiRD-v1/oneiros-loom`)](https://github.com/THiiiRD-v1/oneiros-loom)
* **Paper 1:** [Oneiros Atlas (`10.5281/zenodo.24988414`)](https://doi.org/10.5281/zenodo.24988414) · [GitHub](https://github.com/THiiiRD-v1/oneiros-steering-atlas)
* **Paper 2:** [Oneiros Rosetta (`10.5281/zenodo.25105746`)](https://doi.org/10.5281/zenodo.25105746) · [GitHub](https://github.com/THiiiRD-v1/oneiros-rosetta)
* **Paper 3:** [Oneiros Firewall (`10.5281/zenodo.25144434`)](https://doi.org/10.5281/zenodo.25144434) · [GitHub](https://github.com/THiiiRD-v1/oneiros-firewall)
* **Paper 4:** [Oneiros Polygraph (`10.5281/zenodo.25249530`)](https://doi.org/10.5281/zenodo.25249529) · [GitHub](https://github.com/THiiiRD-v1/oneiros-polygraph)
* **Paper 5:** [Oneiros Neuralese (`10.5281/zenodo.25513245`)](https://doi.org/10.5281/zenodo.25513245) · [GitHub](https://github.com/THiiiRD-v1/oneiros-neuralese) · [OSF](https://doi.org/10.17605/OSF.IO/GMXPD)
* **Methodology:** [Distributed Authorship (`10.5281/zenodo.25142369`)](https://doi.org/10.5281/zenodo.25142369) · [GitHub](https://github.com/THiiiRD-v1/distributed-authorship)
* **Direct Contact:** `oneirosloom@gmail.com`
