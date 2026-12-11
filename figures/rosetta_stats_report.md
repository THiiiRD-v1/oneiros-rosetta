# Project Rosetta (Paper #2) — Machine-Audited Statistical Summary

## 1. 4x4 Cross-Paradigm Telepathy Matrix (v3 + OLMoE Matched-Alpha Diagonal)

| Sender -> Receiver | Best Arm | Top-1 | Top-3 | LitHit | MRR | MedPPL | p(Top-1) | p(Top-3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mamba -> Mamba | `same_brain` | 19/20 (95%) | 19/20 (95%) | 16/20 | 0.958 | 1.90x | 3.63e-24 | 3.80e-15 |
| Mamba -> Crow | `from_mamba_JOINT_high` | 17/20 (85%) | 19/20 (95%) | 7/20 | 0.898 | 2.85x | 7.52e-20 | 3.80e-15 |
| Mamba -> Hermes | `from_mamba_JOINT_mid` | 12/20 (60%) | 16/20 (80%) | 3/20 | 0.734 | 5.18x | 2.11e-11 | 1.73e-10 |
| Mamba -> OLMoE | `from_mamba_JOINT_high` | 5/20 (25%) | 11/20 (55%) | 1/20 | 0.441 | 4.31x | 2.57e-03 | 3.86e-05 |
| Crow -> Mamba | `from_crow_GEN` | 19/20 (95%) | 19/20 (95%) | 13/20 | 0.956 | 2.40x | 3.63e-24 | 3.80e-15 |
| Crow -> Crow | `same_brain` | 19/20 (95%) | 19/20 (95%) | 13/20 | 0.956 | 2.61x | 3.63e-24 | 3.80e-15 |
| Crow -> Hermes | `from_crow_JOINT_high` | 8/20 (40%) | 15/20 (75%) | 2/20 | 0.581 | 4.96x | 2.86e-06 | 3.19e-09 |
| Crow -> OLMoE | `from_crow_JOINT_high` | 7/20 (35%) | 11/20 (55%) | 2/20 | 0.493 | 5.55x | 3.39e-05 | 3.86e-05 |
| Hermes -> Mamba | `from_hermes_JOINT_mid` | 17/20 (85%) | 18/20 (90%) | 11/20 | 0.889 | 2.52x | 7.52e-20 | 2.07e-13 |
| Hermes -> Crow | `from_hermes_JOINT_high` | 14/20 (70%) | 19/20 (95%) | 9/20 | 0.825 | 3.11x | 1.78e-14 | 3.80e-15 |
| Hermes -> Hermes | `same_brain` | 18/20 (90%) | 18/20 (90%) | 14/20 | 0.908 | 4.10x | 6.58e-22 | 2.07e-13 |
| Hermes -> OLMoE | `from_hermes_JOINT_high` | 5/20 (25%) | 11/20 (55%) | 1/20 | 0.449 | 4.85x | 2.57e-03 | 3.86e-05 |
| OLMoE -> Mamba | `from_olmoe_JOINT_high` | 15/20 (75%) | 17/20 (85%) | 7/20 | 0.817 | 3.78x | 3.72e-16 | 7.10e-12 |
| OLMoE -> Crow | `from_olmoe_JOINT_high` | 14/20 (70%) | 16/20 (80%) | 7/20 | 0.763 | 2.70x | 1.78e-14 | 1.73e-10 |
| OLMoE -> Hermes | `from_olmoe_JOINT_high` | 8/20 (40%) | 14/20 (70%) | 2/20 | 0.552 | 9.68x | 2.86e-06 | 4.59e-08 |
| OLMoE -> OLMoE | `same_brain` | 2/20 (10%) | 6/20 (30%) | 1/20 | 0.277 | 1.72x | 2.64e-01 | 6.73e-02 |
| *OLMoE -> OLMoE (matched a=1.50)* | `olmoe_same_a150` | 14/20 (70%) | 18/20 (90%) | 10/20 | 0.814 | 9.12x | 1.78e-14 | 2.07e-13 |

## 2. OLMo-2-7B Zero-Sink Scalpel & 3-Species Zero-Text Multi-Hop Relay

| Experiment / Arm | Top-1 | Top-3 | LitHit | MRR | MedPPL | p(Top-1) |
|---|---:|---:|---:|---:|---:|---:|
| OLMo-2 Same-Brain (a=1.10) | 19/20 (95%) | 20/20 (100%) | 16/20 | 0.975 | 4.95x | 3.63e-24 |
| Mamba -> OLMo-2 (JOINT high) | 13/20 (65%) | 18/20 (90%) | 9/20 | 0.781 | 8.76x | 6.79e-13 |
| Crow -> OLMo-2 (JOINT high) | 14/20 (70%) | 18/20 (90%) | 5/20 | 0.812 | 9.82x | 1.78e-14 |
| Hermes -> OLMo-2 (JOINT high) | 13/20 (65%) | 18/20 (90%) | 4/20 | 0.777 | 11.27x | 6.79e-13 |
| OLMo-2 -> Mamba (JOINT high) | 18/20 (90%) | 18/20 (90%) | 11/20 | 0.920 | 3.34x | 6.58e-22 |
| 3-Species Relay: Hermes->Crow->Mamba | 11/20 (55%) | 17/20 (85%) | 4/20 | 0.723 | 3.09x | 5.38e-10 |
| 3-Species Relay: OLMoE->Crow->Mamba | 9/20 (45%) | 12/20 (60%) | 2/20 | 0.575 | 3.12x | 1.98e-07 |
| 3-Species Relay: Shuffled Hop-2 Ctrl | 2/20 (10%) | 3/20 (15%) | 0/20 | 0.202 | 2.31x | 2.64e-01 |

## 3. Hard Generalization Gauntlet (Zero Leakage: 1477/1500 PH, 285/299 Gen)

- **5x5 Fine-Grained Siblings (25):** Global Top-1 = `17/25 (68.0%, p=1.37e-18)` | Within-5-Sibling = `18/25 (72.0%, p=2.91e-08)` | Shuffled = `1/25`
- **Pure Abstract Concepts (20):** Top-1 = `9/20 (45.0%, p=1.98e-07)` | Top-3 = `16/20 (80.0%)` | Verbatim Literal = `7/20`
- **OOD Breaking News (20):** Top-1 = `13/20 (65.0%)` | Top-3 = `17/20 (85.0%, p=6.79e-13)`
- **OOD Riddles (20):** Top-1 = `13/20 (65.0%)` | Top-3 = `17/20 (85.0%, p=6.79e-13)`
- **Compositional A+B Hybrids (15):** Either Top-1 = `12/15` | Both Top-3 = `4/15 (p=7.38e-05)`

## 4. Protocols A / B / C & Lossless Binary Rosetta Modem

- **Protocol A (Whole Dispatches):** Keywords `0/13` | Exact Numbers `0/11`
- **Protocol B2 (Exact Digits 0-9):** `1/10` (p=0.651, NS)
- **Protocol C1 (Raw Symbolic 0/1):** `10/20` (50.0%, NS)
- **Protocol C2 Interleaved 4-Bit Nibble (`MEET 42 @ 1984`, 49 pkts):** Uncoded `'MMUT 42 @ 1(8<'` (BER `4.46%`) -> Hamming(7,4) `'MEET 42 @ 1<8<'` (BER `2.68%`, `12` blocks repaired, `85.7%` chars vs. Shuffled `50.89%` BER)
- **Protocol C2 Orthogonal Polar (`42@84!`, 84 live bits):** **100.0% Lossless (`0.00%` BER)** — BGE: `'42@84!'` (`84/84`), Zero-Embedder Keyword Decoder: `'42@84!'` (`84/84`)
- **Protocol C3 Multi-Bit Superposition (m=4):** Bit Acc = `73.4%` (p=`1.13e-04`), Shannon Capacity = `0.66` bits/vector

## 5. Cross-Species Madness-Ghost Resurrection (Collapsed Hidden State -> Pure Mamba-1)

| Source Brain -> Mamba | Lucid (R0) | Mid-Collapse (R3) | Deep Collapse (R5) |
|---|---|---|---|
| **LFM2-8B (Conv-MoE)** | 7/12 (58.3% T1, 83% T3, 1.4x PPL, p=1.5e-05) | 7/12 (58.3% T1, 75% T3, 86.0x PPL, p=1.5e-05) | 4/12 (33.3% T1, 75% T3, 102.7x PPL, p=1.4e-02) |
| **AFM-4.5B (ReLU^2)** | 10/12 (83.3% T1, 92% T3, 4.1x PPL, p=9.1e-10) | 3/12 (25.0% T1, 42% T3, 5.0x PPL, p=7.2e-02) | 2/12 (16.7% T1, 25% T3, 2.1x PPL, p=2.6e-01) |
