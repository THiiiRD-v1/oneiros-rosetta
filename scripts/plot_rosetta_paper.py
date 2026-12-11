#!/usr/bin/env python3
"""Project Rosetta (Paper #2) — Final Publication-Grade 6-Figure Plot Suite & Stats Auditor"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE, C_ORANGE, C_TEAL = "#0072B2", "#D55E00", "#009E73"
C_AMBER, C_PURPLE, C_SKY = "#E69F00", "#CC79A7", "#56B4E9"
C_SLATE, C_RED, C_NAVY   = "#475569", "#DC2626", "#0F172A"

MODEL_ORDER = ["mamba", "crow", "hermes", "olmoe"]
MODEL_LABELS = {
    "mamba":  "Pure Mamba-1\n(4096-D, 0% Attn)",
    "crow":   "Gated DeltaNet\n(2560-D, Crow-4B)",
    "hermes": "Dense Llama-3.1\n(4096-D, Hermes-3)",
    "olmoe":  "64-Expert MoE\n(2048-D, OLMoE)",
    "olmo2":  "Zero-Sink Attn\n(4096-D, OLMo-2)",
}
SHORT_LBL = {"mamba": "Mamba", "crow": "Crow", "hermes": "Hermes", "olmoe": "OLMoE", "olmo2": "OLMo-2"}


def save_fig(fig, out_dir: Path, stem: str):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out_dir / (stem + '.png')}")


def load_all(bench_dir: Path):
    paths = {
        "v3":  bench_dir / "rosetta_v3" / "rosetta_v3_summary.json",
        "r2m": bench_dir / "rosetta_r2_mechanisms" / "rosetta_r2_mechanisms_summary.json",
        "r2g": bench_dir / "rosetta_r2_gauntlet" / "rosetta_r2_gauntlet_modem_summary.json",
        "c2f": bench_dir / "rosetta_r2_gauntlet" / "rosetta_c2_hamming_fix_summary.json",
    }
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}


def plot_fig1(data, out_dir: Path):
    v3, r2m = data["v3"], data["r2m"]
    fig, (ax_hm, ax_dw) = plt.subplots(1, 2, figsize=(18.5, 6.9), gridspec_kw={"width_ratios": [1.12, 1.05]})
    mat_t1 = np.zeros((4, 4))
    cell_txt = [["" for _ in range(4)] for _ in range(4)]
    olmoe_same_150 = r2m["scoreboards"]["olmoe_diag"]["olmoe_same_a150"]
    for i, src in enumerate(MODEL_ORDER):
        for j, dst in enumerate(MODEL_ORDER):
            arm = v3["best_cell_arm"][f"{src}_to_{dst}"]
            sc = v3["receiver_scoreboards"][dst][arm]
            t1, t3, lit, ppl = sc["top1_pct"], sc["top3_pct"], sc["literal_hits"], sc["med_ppl"]
            if src == "olmoe" and dst == "olmoe":
                mat_t1[i, j] = olmoe_same_150["top1_pct"]
                cell_txt[i][j] = f"{t1:.0f}%* / {olmoe_same_150['top1_pct']:.0f}%\n(T3: {olmoe_same_150['top3_pct']:.0f}%)\nLit:{olmoe_same_150['literal_hits']}/20 | {olmoe_same_150['med_ppl']:.1f}x"
            else:
                mat_t1[i, j] = t1
                cell_txt[i][j] = f"{t1:.0f}% / {t3:.0f}%\nLit: {lit}/20\nPPL: {ppl:.1f}x"

    im = ax_hm.imshow(mat_t1, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for i in range(4):
        for j in range(4):
            val = mat_t1[i, j]
            fg = "white" if val >= 58 else C_NAVY
            weight = "bold" if (i != j and val >= 70) or (i == j) else "medium"
            ax_hm.text(j, i, cell_txt[i][j], ha="center", va="center", color=fg, fontsize=8.8, fontweight=weight)
            if i == j:
                ax_hm.add_patch(mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#F59E0B", lw=2.3, ls="--"))

    ax_hm.set_xticks(range(4))
    ax_hm.set_yticks(range(4))
    ax_hm.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.8)
    ax_hm.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.8)
    ax_hm.set_xlabel("Receiver Architecture (Blank Neutral Prompt, 0 Words Received)", fontweight="bold", labelpad=8)
    ax_hm.set_ylabel("Sender Architecture (Secret Concept Brain State)", fontweight="bold", labelpad=8)
    ax_hm.set_title("A. 4x4 Zero-Text Causal Transfer Matrix (Top-1% / Top-3%, 12/12 p < 0.003)")
    ax_hm.grid(False)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.044, pad=0.025)
    cbar.set_label("BGE Top-1 Accuracy (% | Chance = 5%)", fontsize=9)
    ax_hm.text(
        0.0, -0.22,
        "Dashed gold = Same-brain ceiling (*OLMoE: 10% @ a=0.95 -> 70%/90% @ matched a=1.50).  "
        "All 12/12 controls (null, rand_ortho, shuf_rosetta): 0/20 litHit, 0-10% Top-1 (NS).",
        transform=ax_hm.transAxes, fontsize=7.9, color=C_SLATE, style="italic"
    )

    pair_rows = []
    for src in MODEL_ORDER:
        for dst in MODEL_ORDER:
            if src == dst:
                continue
            ph_sc = v3["receiver_scoreboards"][dst][f"from_{src}_PH"]
            best_sc = v3["receiver_scoreboards"][dst][v3["best_cell_arm"][f"{src}_to_{dst}"]]
            gm = v3["geometric_maps"][f"{src}_to_{dst}"]
            pair_rows.append((f"{SHORT_LBL[src]} -> {SHORT_LBL[dst]}", ph_sc["top1_pct"], best_sc["top1_pct"],
                              gm["unseen20_ph"]["mean_cos"], gm["unseen20_joint"]["mean_cos"]))
    pair_rows.sort(key=lambda x: x[2])
    y = np.arange(len(pair_rows))
    ph_vals, jt_vals = [r[1] for r in pair_rows], [r[2] for r in pair_rows]

    ax_dw.barh(y - 0.19, ph_vals, height=0.36, color="#94A3B8", alpha=0.85, label="W_PH (1,500 Post-Hoc Anchors Only)")
    ax_dw.barh(y + 0.19, jt_vals, height=0.36, color=C_BLUE, alpha=0.92, label="W_GEN / W_JOINT (+299 Gen-Time Anchors)")
    ax_dw.axvline(5.0, color=C_RED, ls=":", lw=1.3, label="Random Chance (5%)")
    for i, (_, ph_v, jt_v, c_ph, c_jt) in enumerate(pair_rows):
        ax_dw.text(max(ph_v, jt_v) + 1.5, i, f"{jt_v - ph_v:+.0f} pts  (cos {c_ph:.2f}->{c_jt:.2f})",
                   va="center", fontsize=7.8, color=C_NAVY, fontweight="medium")
    ax_dw.set_yticks(y)
    ax_dw.set_yticklabels([r[0] for r in pair_rows], fontsize=8.8)
    ax_dw.set_xlim(0, 146)
    ax_dw.set_xlabel("Live Causal Zero-Text Top-1 Accuracy (%)")
    ax_dw.set_title("B. Bridging the Post-Hoc -> Gen-Time Domain Gap (All 12 Alien Pairs)")
    ax_dw.legend(loc="lower right", fontsize=8.2)
    mean_ph, mean_jt = np.mean(ph_vals), np.mean(jt_vals)
    ax_dw.text(0.62, 0.23, f"Mean Alien Top-1:\n  W_PH    : {mean_ph:.1f}%\n  W_JOINT : {mean_jt:.1f}% ({mean_jt-mean_ph:+.1f} pts)",
               transform=ax_dw.transAxes, fontsize=8.4, family="monospace",
               bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    fig.suptitle("Project Rosetta — Cross-Paradigm, Cross-Dimension Zero-Text Latent Transfer (4096 <-> 2560 <-> 2048)",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig1_rosetta_matrix_domain_wall")


def plot_fig2(data, out_dir: Path):
    v3, r2m = data["v3"], data["r2m"]
    fig, (ax_rec, ax_pca, ax_moe) = plt.subplots(1, 3, figsize=(20.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0, 0.95]})
    rec_specs = [
        ("mamba",  "Mamba-1\n0% Attn\nSink 0.70x", ["hermes", "crow", "olmoe"], "v3"),
        ("crow",   "Crow-4B\nDeltaNet\nSink 0.87x", ["mamba", "hermes", "olmoe"], "v3"),
        ("olmo2",  "OLMo-2-7B\nPure Attn\nSink 0.28x", ["mamba", "crow", "hermes"], "r2m"),
        ("hermes", "Hermes-3\nDense GQA\nSink 27.6x", ["mamba", "crow", "olmoe"], "v3"),
        ("olmoe",  "OLMoE-1B\n64-MoE\nSink 43.0x", ["mamba", "hermes", "crow"], "v3"),
    ]
    t1_m, t3_m, lit_m, ppl_m, xlabels = [], [], [], [], []
    for dst, lbl, srcs, source in rec_specs:
        scs = [v3["receiver_scoreboards"][dst][v3["best_cell_arm"][f"{s}_to_{dst}"]] if source == "v3"
               else r2m["scoreboards"]["olmo2_scalpel"][f"from_{s}_JOINT_high"] for s in srcs]
        t1_m.append(float(np.mean([s["top1_pct"] for s in scs])))
        t3_m.append(float(np.mean([s["top3_pct"] for s in scs])))
        lit_m.append(float(np.mean([s["literal_pct"] for s in scs])))
        ppl_m.append(float(np.mean([s["med_ppl"] for s in scs])))
        xlabels.append(lbl)

    x, w = np.arange(len(rec_specs)), 0.26
    ax_rec.bar(x - w, t1_m, width=w, color=C_BLUE, label="Mean Alien Top-1 %")
    ax_rec.bar(x,     t3_m, width=w, color=C_TEAL, label="Mean Alien Top-3 %")
    ax_rec.bar(x + w, lit_m, width=w, color=C_AMBER, label="Mean Literal Stem %")
    for i in range(len(rec_specs)):
        ax_rec.text(x[i] - w, t1_m[i] + 1.5, f"{t1_m[i]:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_BLUE)
        ax_rec.text(x[i],     t3_m[i] + 1.5, f"{t3_m[i]:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_TEAL)
        pc, bc = ("#B91C1C", "#FEE2E2") if ppl_m[i] > 6.5 else ("#047857", "#ECFDF5")
        ax_rec.text(x[i], max(t3_m[i], t1_m[i]) + 9.0, f"PPL: {ppl_m[i]:.1f}x", ha="center", va="bottom", fontsize=7.8,
                    fontweight="bold", color=pc, bbox=dict(boxstyle="round,pad=0.22", facecolor=bc, edgecolor=pc, lw=0.8))
    ax_rec.axvspan(-0.5, 2.5, color="#ECFDF5", alpha=0.45, zorder=0)
    ax_rec.axvline(2.5, color=C_RED, ls="--", lw=1.3)
    ax_rec.text(1.0, 111.5, "Zero-Sink Receivers (<=1.0x)  ->  90% Top-3", ha="center", fontsize=8.4, fontweight="bold", color="#047857")
    ax_rec.text(3.5, 111.5, "High-Sink Attn", ha="center", fontsize=8.4, fontweight="bold", color="#991B1B")
    ax_rec.set_xticks(x); ax_rec.set_xticklabels(xlabels, fontsize=8.4); ax_rec.set_ylim(0, 118)
    ax_rec.set_ylabel("Mean Live Alien Reception Accuracy (%)")
    ax_rec.set_title("A. Two-Factor Receiver Law (Zero-Sink + Recurrent Denoising)")
    ax_rec.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=7.8)

    hd = r2m["scoreboards"]["hermes_denoise"]
    pca_arms = [("m2h_raw","M->H\nRaw"),("m2h_pca_gen32","M->H\nPCA-32"),("m2h_pca_gen64","M->H\nPCA-64"),
                ("m2h_pca_gen128","M->H\nPCA-128"),("c2h_raw","C->H\nRaw"),("c2h_pca_gen64","C->H\nPCA-64"),("c2h_pca_gen128","C->H\nPCA-128")]
    px = np.arange(len(pca_arms))
    ax_pca.bar(px - 0.18, [hd[k]["top1_pct"] for k, _ in pca_arms], width=0.35, color=[C_ORANGE if "raw" in k else "#64748B" for k, _ in pca_arms], alpha=0.92, label="Top-1 % (Orange=Raw)")
    ax_pca.bar(px + 0.18, [hd[k]["top3_pct"] for k, _ in pca_arms], width=0.35, color=C_SKY, alpha=0.75, label="Top-3 %")
    ax_pca.axvline(3.5, color="#94A3B8", ls=":", lw=1.2)
    for i, (k, _) in enumerate(pca_arms):
        ax_pca.text(px[i], hd[k]["top3_pct"] + 2.5, f"{hd[k]['med_ppl']:.1f}x", ha="center", fontsize=7.5, color=C_SLATE)
    ax_pca.set_xticks(px); ax_pca.set_xticklabels([l for _, l in pca_arms], fontsize=7.8); ax_pca.set_ylim(0, 92)
    ax_pca.set_ylabel("Accuracy (%)  [Labels = MedPPL]"); ax_pca.set_title("B. Hermes PCA Denoising Falsified")
    ax_pca.legend(loc="upper right", fontsize=7.8)

    od = r2m["scoreboards"]["olmoe_diag"]
    alphas, keys = [0.95, 1.20, 1.35, 1.50], ["olmoe_same_a095", "olmoe_same_a120", "olmoe_same_a135", "olmoe_same_a150"]
    ax_moe.plot(alphas, [od[k]["top1_pct"] for k in keys], color=C_PURPLE, lw=2.6, marker="o", ms=7, label="Same-Brain Top-1 %")
    ax_moe.plot(alphas, [od[k]["top3_pct"] for k in keys], color=C_TEAL, lw=2.2, ls="--", marker="^", ms=6.5, label="Same-Brain Top-3 %")
    ax_moe.scatter([1.20], [od["olmoe_rand_ortho_a120"]["top1_pct"]], color=C_RED, marker="X", s=95, zorder=6, label="Rand-Ortho @1.20 (0%)")
    ax_moe.axvspan(1.20, 1.35, color="#FCE7F3", alpha=0.6, zorder=0)
    ax_moe.text(1.275, 14, "64-Expert\nRouter\nCliff", ha="center", fontsize=7.8, fontweight="bold", color="#9D174D")
    ax_moe_r = ax_moe.twinx()
    ax_moe_r.plot(alphas, [od[k]["med_ppl"] for k in keys], color=C_ORANGE, lw=1.9, ls=":", marker="s", ms=5.5, label="MedPPL (right)")
    ax_moe_r.set_ylabel("Median PPL Ratio", color=C_ORANGE); ax_moe_r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_moe_r.set_ylim(0, 12.5); ax_moe_r.grid(False)
    ax_moe.set_xlabel("Centered Steering Alpha (OLMoE Same-Brain)"); ax_moe.set_ylabel("Accuracy (%)"); ax_moe.set_ylim(-4, 102)
    ax_moe.set_title("C. OLMoE Matched-Alpha Router Hysteresis")
    h1, l1 = ax_moe.get_legend_handles_labels(); h2, l2 = ax_moe_r.get_legend_handles_labels()
    ax_moe.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4)

    fig.suptitle("Causal Dissection of Receiver Sensitivity: Zero-Sink Geometry, Denoising & Router Hysteresis",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig2_universal_receiver_law")


def plot_fig3(data, out_dir: Path):
    r2m = data["r2m"]
    fig, (ax_svd, ax_n, ax_rel) = plt.subplots(1, 3, figsize=(20.0, 5.9))
    ks = [8, 16, 32, 64, 128, 256]
    ax_svd.plot(ks, [r2m["scoreboards"]["mamba_cap_hop2"][f"c2m_rank_{k:03d}"]["top1_pct"] for k in ks], color=C_AMBER, lw=2.6, marker="o", ms=7, label="Crow->Mamba Top-1 %")
    ax_svd.plot(ks, [r2m["scoreboards"]["mamba_cap_hop2"][f"c2m_rank_{k:03d}"]["top3_pct"] for k in ks], color=C_AMBER, lw=1.7, ls="--", marker="o", ms=5, alpha=0.75, label="Crow->Mamba Top-3 %")
    ax_svd.plot(ks, [r2m["scoreboards"]["crow_cap_hop1"][f"m2c_rank_{k:03d}"]["top1_pct"] for k in ks], color=C_TEAL, lw=2.6, marker="^", ms=7, label="Mamba->Crow Top-1 %")
    ax_svd.plot(ks, [r2m["scoreboards"]["crow_cap_hop1"][f"m2c_rank_{k:03d}"]["top3_pct"] for k in ks], color=C_TEAL, lw=1.7, ls="--", marker="^", ms=5, alpha=0.75, label="Mamba->Crow Top-3 %")
    ax_svd.axvline(128, color=C_NAVY, ls=":", lw=1.5)
    ax_svd.text(124, 18, "Saturation Knee\nk = 128 (3.1% width)", ha="right", fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    ax_svd.axhline(5.0, color=C_RED, ls=":", lw=1.1, alpha=0.8)
    ax_svd.set_xscale("log", base=2); ax_svd.set_xticks(ks); ax_svd.set_xticklabels([str(k) for k in ks]); ax_svd.set_ylim(0, 102)
    ax_svd.set_xlabel("Exact SVD Bottleneck Rank k (Log2 Scale)"); ax_svd.set_ylabel("Live Zero-Text Transfer Accuracy (%)")
    ax_svd.set_title("A. Shared Subspace Width (4096 <-> 2560 SVD Bottleneck)"); ax_svd.legend(loc="upper left", fontsize=7.8)

    ns = [25, 50, 100, 200, 299]
    ax_n.plot(ns, [r2m["scoreboards"]["mamba_cap_hop2"][f"c2m_anchors_{n:03d}"]["top1_pct"] for n in ns], color=C_BLUE, lw=2.8, marker="o", ms=7.5, label="Top-1 % (Crow->Mamba)")
    ax_n.plot(ns, [r2m["scoreboards"]["mamba_cap_hop2"][f"c2m_anchors_{n:03d}"]["top3_pct"] for n in ns], color=C_TEAL, lw=2.2, ls="--", marker="^", ms=6.5, label="Top-3 %")
    ax_n.plot(ns, [r2m["scoreboards"]["mamba_cap_hop2"][f"c2m_anchors_{n:03d}"]["literal_pct"] for n in ns], color=C_ORANGE, lw=2.2, ls="-.", marker="s", ms=6, label="Exact Literal Stem %")
    ax_n.axvspan(50, 100, color="#FEF3C7", alpha=0.55, zorder=0)
    ax_n.text(75, 11, "Phase Snap\n(30% -> 65%)", ha="center", fontsize=8.0, fontweight="bold", color="#92400E")
    ax_n.annotate("Channel opens:\nN=25 (p=0.0026)", xy=(25, 25), xytext=(22, 69), fontsize=7.8, fontweight="bold", color=C_BLUE,
                  arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax_n.set_ylim(0, 104); ax_n.set_xlim(15, 315)
    ax_n.set_xlabel("Number of Shared Gen-Time Anchors N (Zero Post-Hoc)"); ax_n.set_ylabel("Live Zero-Text Transfer Accuracy (%)")
    ax_n.set_title("B. Minimum Shared Dictionary Size (Sample Efficiency)"); ax_n.legend(loc="lower right", fontsize=8.0)

    m_sc, c_sc = r2m["scoreboards"]["mamba_cap_hop2"], r2m["scoreboards"]["crow_cap_hop1"]
    rel_arms = [("Hop-1\nH->Crow", c_sc["hop1_hermes_to_crow"], C_SKY), ("3-Species\nH->C->M", m_sc["relay_hermes_crow_mamba"], C_BLUE),
                ("Hop-1\nO->Crow", c_sc["hop1_olmoe_to_crow"], "#D8B4FE"), ("3-Species\nO->C->M", m_sc["relay_olmoe_crow_mamba"], C_PURPLE),
                ("Shuf Hop-2\nControl", m_sc["relay_shuf_hop2_ctrl"], "#94A3B8")]
    rx = np.arange(len(rel_arms))
    ax_rel.bar(rx - 0.18, [a[1]["top1_pct"] for a in rel_arms], width=0.34, color=[a[2] for a in rel_arms], label="Top-1 %")
    ax_rel.bar(rx + 0.18, [a[1]["top3_pct"] for a in rel_arms], width=0.34, color=[a[2] for a in rel_arms], alpha=0.45, edgecolor=C_NAVY, lw=0.8, hatch="//", label="Top-3 %")
    ax_rel.axhline(5.0, color=C_RED, ls=":", lw=1.1, label="Top-1 Chance (5%)")
    for i, (_, sc, _) in enumerate(rel_arms):
        p_txt = f"p={sc['p_top1']:.1e}" if sc["p_top1"] < 0.01 else "NS"
        ax_rel.text(rx[i], sc["top3_pct"] + 2.5, f"{sc['top1_pct']:.0f}/{sc['top3_pct']:.0f}%\n({p_txt})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax_rel.set_xticks(rx); ax_rel.set_xticklabels([a[0] for a in rel_arms], fontsize=8.3); ax_rel.set_ylim(0, 114)
    ax_rel.set_ylabel("Live Accuracy (%)  [Zero Words Passed]")
    ax_rel.set_title("C. 3-Species Zero-Text Multi-Hop Relay (Intermediate Text Discarded)")
    ax_rel.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Shared Latent Channel Bandwidth: Rank Bottleneck, Sample Efficiency & 3-Species Relay",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig3_capacity_and_multihop")


def plot_fig4(data, out_dir: Path):
    g = data["r2g"]["part1_gauntlet"]
    fig, (ax_g, ax_h) = plt.subplots(1, 2, figsize=(17.8, 6.2), gridspec_kw={"width_ratios": [1.35, 0.95]})
    cats = [
        ("5x5 Siblings\n(25 Global)",     g["siblings_joint"]["top1_pct"],           g["siblings_joint"]["top3_pct"], g["siblings_shuf"]["top1_pct"],           g["siblings_joint"]["p_top1"]),
        ("5x5 Siblings\n(Within-5)",      g["siblings_joint"]["within_cluster_pct"], np.nan,                          g["siblings_shuf"]["within_cluster_pct"], g["siblings_joint"]["within_cluster_p"]),
        ("Pure Abstracts\n(20 Concepts)", g["abstract_joint"]["top1_pct"],           g["abstract_joint"]["top3_pct"], g["abstract_shuf"]["top1_pct"],           g["abstract_joint"]["p_top1"]),
        ("OOD Breaking\nNews (20)",       g["ood_news"]["top1_pct"],                 g["ood_news"]["top3_pct"],       5.0,                                      g["ood_news"]["p_top1"]),
        ("OOD Riddles\n(No Naming, 20)",  g["ood_riddle"]["top1_pct"],               g["ood_riddle"]["top3_pct"],     5.0,                                      g["ood_riddle"]["p_top1"]),
    ]
    x, w = np.arange(len(cats)), 0.25
    ax_g.bar(x - w, [c[1] for c in cats], width=w, color=C_BLUE, label="Rosetta Top-1 (or Within-5) %")
    for i, c in enumerate(cats):
        if not np.isnan(c[2]):
            ax_g.bar(x[i], c[2], width=w, color=C_TEAL, label=("Rosetta Top-3 %" if i == 0 else None))
    ax_g.bar(x + w, [c[3] for c in cats], width=w, color="#94A3B8", alpha=0.85, label="Shuffled Control / Chance")
    for i, (_, t1, t3, sh, pv) in enumerate(cats):
        ax_g.text(x[i] - w, t1 + 1.8, f"{t1:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)
        if not np.isnan(t3):
            ax_g.text(x[i], t3 + 1.8, f"{t3:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_TEAL)
        ax_g.text(x[i] + w, sh + 1.8, f"{sh:.0f}%", ha="center", fontsize=7.8, color=C_SLATE)
        ax_g.text(x[i] - 0.1, max(t1, 0 if np.isnan(t3) else t3) + 7.5, f"p={pv:.1e}", ha="center", fontsize=7.6, style="italic", color=C_NAVY)
    ax_g.set_xticks(x); ax_g.set_xticklabels([c[0] for c in cats], fontsize=8.8); ax_g.set_ylim(0, 108)
    ax_g.set_ylabel("Zero-Leakage Live Accuracy (%)")
    ax_g.set_title("A. Hard Generalization Gauntlet (Crow 2560-D -> Mamba 4096-D, 0 Leaks)"); ax_g.legend(loc="upper right", fontsize=8.2)

    hyb = g["hybrids_15"]
    h_lbls = ["Either A or B\nin Top-1", "Both A & B\nin Top-3", "Both A & B\nin Top-2", "Both Literal\nStems"]
    cnts = [hyb["either_top1"], hyb["both_top3"], hyb["both_top2"], hyb["both_literal"]]
    h_vals, h_ch = [100.0 * c / 15 for c in cnts], [10.0, 1.58, 0.53, 0.0]
    hx = np.arange(len(h_lbls))
    ax_h.bar(hx, h_vals, width=0.52, color=[C_AMBER, C_TEAL, C_BLUE, "#94A3B8"], alpha=0.92)
    for i, (v, ch, cnt) in enumerate(zip(h_vals, h_ch, cnts)):
        ax_h.text(hx[i], v + 2.0, f"{cnt}/15\n({v:.1f}%)", ha="center", fontsize=8.3, fontweight="bold", color=C_NAVY)
        if ch > 0:
            ax_h.plot([hx[i] - 0.30, hx[i] + 0.30], [ch, ch], color=C_RED, lw=1.6, ls="--")
    ax_h.set_xticks(hx); ax_h.set_xticklabels(h_lbls, fontsize=8.5); ax_h.set_ylim(0, 106)
    ax_h.set_ylabel("Share of 15 Summed (0.5 A + 0.5 B) Pairs (%)")
    ax_h.set_title("B. Compositional Hybrids: Winner-Take-All Attractor Capture")
    quote_box = ("Verbatim Cross-Species Highlights (0 Words Sent):\n"
                 "- Abstract (7/20 lit): Entropy, Inflation, Gravity,\n"
                 "  Photosynthesis, Empathy, Justice, Paradox\n"
                 "- OOD Riddle [Cathedral]: 'I am a place of worship,\n"
                 "  A home for the divine... What am I?'\n"
                 "- Hybrid [Hourglass+Telescope] -> 'A prism' (glass+optics)")
    ax_h.text(0.35, 0.56, quote_box, transform=ax_h.transAxes, fontsize=7.9,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    fig.suptitle("Zero-Leakage Generalization: Fine-Grained Siblings, Abstract Concepts, OOD Genres & Compositional Limits",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig4_hard_gauntlet")


def plot_fig5(data, out_dir: Path):
    p2, c2f = data["r2g"]["part2_protocols"], data["c2f"]
    fig = plt.figure(figsize=(18.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.15, 1.0], wspace=0.26, hspace=0.42)
    ax_lad, ax_str, ax_c3 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    ladder = [
        ("Proto A: Whole Dispatch\n(Exact Numbers, 0/11)",          0.0,   "#94A3B8", "Native Cliff"),
        ("Proto A: Whole Dispatch\n(Keywords, 0/13)",               0.0,   "#94A3B8", "Native Cliff"),
        ("Proto B2: Raw Digits\n(0-9 Probe, 1/10)",                10.0,   "#94A3B8", "Chance=10%"),
        ("Proto C1: Raw 0/1 Bits\n(No Carriers, 10/20)",           50.0,   "#64748B", "Chance=50%"),
        ("Proto C2: Shuffled Ctrl\n(Nibble Bit Acc)", (1.0 - c2f["nibble_interleaved_shuffled"]["hamming_data_ber"]) * 100, "#CBD5E1", "Control=50%"),
        ("Proto C2: 4-Bit Nibble\n(Uncoded Data Bits)", (1.0 - c2f["nibble_interleaved_nominal"]["raw_data_ber"]) * 100, C_SKY, "4 bits/thought"),
        ("Proto C2: 4-Bit Nibble\n+ Hamming(7,4) FEC", (1.0 - c2f["nibble_interleaved_nominal"]["hamming_data_ber"]) * 100, C_BLUE, "12 FEC fixes"),
        ("Proto C2: Polar Binary\n(BGE Decoder, 84/84)", (1.0 - c2f["polar_orthogonal_nominal"]["bge_hamming_ber"]) * 100, C_TEAL, "100% LOSSLESS"),
        ("Proto C2: Polar Binary\n(Zero-Emb KW, 84/84)", c2f["polar_orthogonal_nominal"]["kw_bit_acc"] * 100, "#047857", "Zero-Embedder KW"),
    ]
    y = np.array([0, 1, 2, 3, 4, 5.55, 6.55, 7.55, 8.55])
    ax_lad.barh(y, [r[1] for r in ladder], color=[r[2] for r in ladder], height=0.66, edgecolor="white")
    ax_lad.axhline(4.78, color=C_RED, ls="--", lw=1.4)
    ax_lad.text(132, 4.92, "Carrier-Modulated Shannon Modem  ^", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")
    ax_lad.text(132, 4.62, "Native Symbolic Cliff & Controls   v", ha="right", va="top", fontsize=8.2, fontweight="bold", color="#991B1B")
    for i, (_, v, _, tag) in enumerate(ladder):
        ax_lad.text(min(v + 1.5, 103), y[i], f"{v:5.1f}%  ({tag})", va="center", fontsize=8.2, fontweight=("bold" if v >= 95 else "normal"), color=C_NAVY)
    ax_lad.set_yticks(y); ax_lad.set_yticklabels([r[0] for r in ladder], fontsize=8.4); ax_lad.set_xlim(0, 136)
    ax_lad.set_xlabel("Exact Bit / Symbol Recovery Accuracy (%)")
    ax_lad.set_title("A. Information-Theoretic Bandwidth Ladder (Crow 2560-D -> Mamba 4096-D)")

    ax_str.axis("off"); ax_str.set_title("B. Live Zero-Text String Reconstruction & Hamming(7,4) FEC Repair", pad=10)
    def draw_char_row(ax, y0, label, text, ref, box_w=0.056, x_start=0.22):
        ax.text(x_start - 0.02, y0 + 0.08, label, ha="right", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY)
        for idx, ch in enumerate(text):
            ok = (idx < len(ref) and ch == ref[idx])
            fc, ec, tc = ("#DCFCE7", "#16A34A", "#14532D") if ok else ("#FEE2E2", "#DC2626", "#991B1B")
            ax.add_patch(mpatches.FancyBboxPatch((x_start + idx * box_w, y0), box_w * 0.86, 0.16,
                                                 boxstyle="round,pad=0.01", facecolor=fc, edgecolor=ec, lw=1.1))
            ax.text(x_start + idx * box_w + box_w * 0.43, y0 + 0.08, "_" if ch == " " else ch,
                    ha="center", va="center", fontsize=9.0, family="monospace", fontweight="bold", color=tc)
    nib_nom, pol_nom = c2f["nibble_interleaved_nominal"], c2f["polar_orthogonal_nominal"]
    draw_char_row(ax_str, 0.78, "Target (14B):",  nib_nom["true_msg"],            nib_nom["true_msg"])
    draw_char_row(ax_str, 0.56, "Uncoded (71%):", nib_nom["raw_decoded_str"],     nib_nom["true_msg"])
    draw_char_row(ax_str, 0.34, "Hamming (86%):", nib_nom["hamming_decoded_str"], nib_nom["true_msg"])
    draw_char_row(ax_str, 0.06, "Polar (100%):",  pol_nom["bge_hamming_str"],     pol_nom["true_msg"])
    ax_str.text(0.58, 0.14, "<- 84/84 bits (0.00% BER)\n    BGE & Zero-Emb KW exact", va="center", fontsize=8.3, fontweight="bold", color="#047857")
    ax_str.set_xlim(0, 1.03); ax_str.set_ylim(-0.02, 1.02)

    c3, ms = p2["protocol_c3_superpos"], [2, 3, 4]
    b_acc, sh_b, pvs = [c3[f"m{m}"]["bit_acc"] * 100 for m in ms], [c3[f"m{m}"]["shannon_bits_per_vec"] for m in ms], [c3[f"m{m}"]["p_bit"] for m in ms]
    x3 = np.arange(len(ms))
    ax_c3.bar(x3 - 0.17, b_acc, width=0.32, color=C_PURPLE, alpha=0.90, label="Per-Bit Accuracy (%)")
    ax_c3.axhline(50.0, color=C_RED, ls=":", lw=1.2, label="Chance (50%)")
    ax_c3.set_ylim(0, 122); ax_c3.set_ylabel("Bit Accuracy (%)", color=C_PURPLE)
    ax_c3.set_xticks(x3); ax_c3.set_xticklabels([f"m = {m} bits/vec\n(2^{m}={1<<m} pkts)" for m in ms], fontsize=8.6)
    ax_c3.set_title("C. Protocol C3: Parallel Multi-Bit Superposition (1 Vector)")
    ax_c3_r = ax_c3.twinx()
    ax_c3_r.plot(x3 + 0.17, sh_b, color=C_ORANGE, lw=2.5, marker="D", ms=7.5, label="Shannon Bits / Vector")
    ax_c3_r.set_ylabel("Effective Shannon Capacity (bits/vec)", color=C_ORANGE); ax_c3_r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_c3_r.set_ylim(0, 1.25); ax_c3_r.grid(False)
    for i in range(len(ms)):
        ax_c3.text(x3[i] - 0.17, b_acc[i] + 2.2, f"{b_acc[i]:.1f}%\n(p={pvs[i]:.1e})", ha="center", fontsize=7.6, color=C_NAVY, fontweight="bold")
        ax_c3_r.text(x3[i] + 0.17, sh_b[i] + 0.05, f"{sh_b[i]:.2f} b/v", ha="center", fontsize=8.0, color=C_ORANGE, fontweight="bold")
    h1, l1 = ax_c3.get_legend_handles_labels(); h2, l2 = ax_c3_r.get_legend_handles_labels()
    ax_c3.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.3)

    fig.suptitle("The Binary Rosetta Modem: Overcoming the Native Symbolic Cliff via Shannon Carrier Modulation & FEC",
                 fontsize=13.5, fontweight="bold", y=1.01)
    save_fig(fig, out_dir, "fig5_shannon_modem")


def plot_fig6(data, out_dir: Path):
    pc, cg = data["r2g"]["part3_event_horizon"]["phase_curves"], data["r2g"]["part3_event_horizon"]["cross_species_ghosts"]
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6))
    specs = [
        (axes[0, 0], "lfm2",  "A. LFM2-8B (Conv-MoE): 216x PPL, 100% Redacted Intact", C_PURPLE),
        (axes[0, 1], "afm",   "B. AFM-4.5B (ReLU^2): Low-PPL Illusion, Erased Internal Core", C_ORANGE),
        (axes[1, 0], "mamba", "C. Pure Mamba-1 (0% Attn): Smooth Graceful Decay", C_AMBER),
    ]
    for ax, tag, title, col in specs:
        rungs = pc[tag]
        alphas, red_t1, gh_t1, ppls = [r["alpha"] for r in rungs], [r["redacted_top1_pct"] for r in rungs], [r["ghost_top1_pct"] for r in rungs], [r["med_ppl"] for r in rungs]
        ax.plot(alphas, red_t1, color=C_BLUE, lw=2.5, marker="o", ms=7, label="[MASK]-Redacted Text Top-1 %")
        ax.plot(alphas, gh_t1,  color=C_TEAL, lw=2.5, ls="--", marker="^", ms=7, label="Same-Brain Ghost Top-1 %")
        ax.axhline(8.33, color=C_RED, ls=":", lw=1.1, label="Chance (8.3%)")
        ax.set_ylim(-5, 112); ax.set_xlabel("Steering Multiplier (alpha)"); ax.set_ylabel("BGE Top-1 Accuracy (%)"); ax.set_title(title)
        ax_r = ax.twinx()
        ax_r.plot(alphas, ppls, color=col, lw=2.0, ls=":", marker="s", ms=6, label="Surface MedPPL (right, log)")
        ax_r.set_yscale("log"); ax_r.set_ylim(0.8, 850); ax_r.set_ylabel("Median PPL Ratio [log]", color=col)
        ax_r.tick_params(axis="y", labelcolor=col); ax_r.grid(False)
        for a_v, p_v in zip(alphas, ppls):
            if p_v >= 10 or a_v == alphas[-1]:
                y_pos = p_v * 0.62 if (tag == "mamba" and a_v == alphas[-1]) else p_v * 1.38
                ax_r.text(a_v, y_pos, f"{p_v:.0f}x" if p_v >= 10 else f"{p_v:.1f}x", ha="center", fontsize=7.8, fontweight="bold", color=col)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.6)

    ax_x, stages, sx = axes[1, 1], ["lucid", "mid_collapse", "deep_collapse"], np.arange(3)
    lfm_t1, lfm_t3 = [cg["lfm2"][s]["top1_pct"] for s in stages], [cg["lfm2"][s]["top3_pct"] for s in stages]
    afm_t1, afm_t3 = [cg["afm"][s]["top1_pct"]  for s in stages], [cg["afm"][s]["top3_pct"]  for s in stages]
    ax_x.plot(sx, lfm_t1, color=C_PURPLE, lw=3.0, marker="s", ms=8.5, label="LFM2 (Conv-MoE) -> Mamba Top-1 %")
    ax_x.plot(sx, lfm_t3, color=C_PURPLE, lw=1.8, ls="--", marker="s", ms=6, alpha=0.65, label="LFM2 -> Mamba Top-3 %")
    ax_x.plot(sx, afm_t1, color=C_ORANGE, lw=3.0, marker="D", ms=8.5, label="AFM (ReLU^2) -> Mamba Top-1 %")
    ax_x.plot(sx, afm_t3, color=C_ORANGE, lw=1.8, ls="--", marker="D", ms=6, alpha=0.65, label="AFM -> Mamba Top-3 %")
    ax_x.axhline(8.33, color=C_RED, ls=":", lw=1.2, label="Chance (8.3%)")
    ax_x.annotate("LFM2 @ 86x PPL -> Mamba:\n58.3% T1 (0% drop, p=1.5e-5)", xy=(1, lfm_t1[1]), xytext=(0.72, 86),
                  fontsize=8.0, fontweight="bold", color="#6B21A8",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#FAF5FF", edgecolor=C_PURPLE),
                  arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.3))
    ax_x.annotate("LFM2 @ 103x Deep:\n33% T1 / 75% T3\n(exceeds LFM2's 17%)", xy=(2, lfm_t1[2]), xytext=(1.22, 57),
                  fontsize=7.8, fontweight="bold", color="#6B21A8", arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2))
    ax_x.annotate("AFM ReLU^2 Deep (2.1x PPL):\n16.7% NS (0/12 lit -> 'Bison')", xy=(2, afm_t1[2]), xytext=(0.90, 14),
                  fontsize=7.9, fontweight="bold", color="#9A3412",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor=C_ORANGE),
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3))
    ax_x.set_xticks(sx)
    ax_x.set_xticklabels(["Lucid (R0)\nLFM2:1.4x | AFM:4.1x", "Mid-Collapse (R3)\nLFM2:86x | AFM:5.0x", "Deep Collapse (R5)\nLFM2:103x | AFM:2.1x"], fontsize=8.5)
    ax_x.set_ylim(0, 108); ax_x.set_ylabel("Resurrected Accuracy Inside Pure Mamba-1 (%)")
    ax_x.set_title("D. Cross-Species Ghost Resurrection: Double Dissociation Crossover"); ax_x.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Event-Horizon Forensics: The Perplexity Illusion & Cross-Species Collapse Readout", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig6_event_horizon_ghosts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_figures")
    args = parser.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = load_all(Path(args.bench_dir))
    for fn in (plot_fig1, plot_fig2, plot_fig3, plot_fig4, plot_fig5, plot_fig6):
        fn(data, out_dir)
    print(f"\n[DONE] All 6 polished figures saved to: {out_dir}")

if __name__ == "__main__":
    main()
