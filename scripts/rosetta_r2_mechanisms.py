#!/usr/bin/env python3
"""
Project Rosetta Round 2 (Run #1) — Mechanistic Scalpel, Channel Capacity & 3-Species Multi-Hop Relay
Built on Oneiros Loom v5.6.7 (wake_loop_v5_4.py) & reuses cached v3 Stage 1 extracts.

Modules (each checkpointed independently to Drive; each model loaded at most ONCE):
  M1. Causal Scalpel (OLMo-2-7B, Pure Softmax Attention + 0.28x Zero-Sink):
      Decouples Recurrence vs. Zero-Sink Geometry as the driver of the Universal Receiver Law.
  M2. Dense Hermes PCA Subspace Denoising Rescue (k=32, 64, 128) & OLMoE Matched-Alpha Diagonal Fix.
  M3. Universal Channel Capacity Laws (Live Causal Injection):
      - Exact SVD Rank Bottleneck (k = 8, 16, 32, 64, 128, 256) on Mamba->Crow & Crow->Mamba.
      - Pure Gen-Time Sample Efficiency (N = 25, 50, 100, 200, 299) on Crow->Mamba.
  M4. 3-Species Zero-Text Multi-Hop Alien Relay (ZERO words between any hop, zero circularity):
      - Hermes (4096) -> Crow (2560) -> Mamba (4096)
      - OLMoE  (2048) -> Crow (2560) -> Mamba (4096)
      - Plus Shuffled-Hop-2 control & OLMo-2 -> Mamba reverse check.
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

for _p in [os.getcwd(), "/content", "/content/drive/MyDrive/OneirosLoom"]:
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import wake_loop_v5_4 as wl
import rosetta_v3_matrix as rv3


V3_DIR = Path("/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_v3")
DEFAULT_OUT_DIR = Path("/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_r2_mechanisms")

OLMO2_SPEC = {
    "tag": "olmo2",
    "name": "Pure Attn Zero-Sink (OLMo-2)",
    "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
    "alpha_same": 1.10,
    "alpha_mid": 1.05,
    "alpha_high": 1.35,
}


# =============================================================================
# 1. EXACT LINEAR OPERATOR, RANK-K SVD BOTTLENECK & SUBSPACE DENOISING HELPERS
# =============================================================================

def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def clear_hf_cache():
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print("  [Disk] Cleared ~/.cache/huggingface/hub.")


def fit_joint_matrix(src_b: dict, dst_b: dict, lam: float = None, w_gen: float = None, seed: int = 42):
    """
    Fit CV-tuned Weighted Dual Ridge W_JOINT (1500 PH + 299 Gen) and return the explicit
    dense linear operator B (D_src, D_dst) so exact rank-k SVD truncation is instant.
    """
    X_ph, Y_ph = src_b["ph_anchors"], dst_b["ph_anchors"]
    X_gen, Y_gen = src_b["gen_anchors"], dst_b["gen_anchors"]
    n_ph, n_g = X_ph.shape[0], X_gen.shape[0]

    if lam is None or w_gen is None:
        rng = np.random.default_rng(seed)
        perm_g = rng.permutation(n_g)
        n_tr = int(n_g * 0.80)
        g_tr, g_te = perm_g[:n_tr], perm_g[n_tr:]
        X_j_tr = np.concatenate([X_ph, X_gen[g_tr]], axis=0)
        Y_j_tr = np.concatenate([Y_ph, Y_gen[g_tr]], axis=0)
        best_cfg, best_cos = (1.5, 6.0), -1.0
        for wg in [3.0, 6.0, 12.0]:
            w_vec = np.concatenate([np.ones(n_ph), np.full(len(g_tr), wg)], axis=0)
            for l_c in [0.5, 1.5, 4.0]:
                m = rv3.WeightedDualRidgeTranslator(lam=l_c).fit(X_j_tr, Y_j_tr, weights=w_vec)
                sc = rv3.eval_retrieval(m.transform(X_gen[g_te]), Y_gen[g_te])["mean_cos"]
                if sc > best_cos:
                    best_cos, best_cfg = sc, (l_c, wg)
        lam, w_gen = best_cfg

    X_full = np.concatenate([X_ph, X_gen], axis=0)
    Y_full = np.concatenate([Y_ph, Y_gen], axis=0)
    w_full = np.concatenate([np.ones(n_ph), np.full(n_g, w_gen)], axis=0)
    m_full = rv3.WeightedDualRidgeTranslator(lam=lam).fit(X_full, Y_full, weights=w_full)
    # Explicit linear operator B = X_w^T @ alpha_mat  (D_src, D_dst)
    B = (m_full.X_w.T @ m_full.alpha_mat).astype(np.float32)

    rng_s = np.random.default_rng(seed + 999)
    shuf_perm = rng_s.permutation(X_full.shape[0])
    m_shuf = rv3.WeightedDualRidgeTranslator(lam=lam).fit(X_full, Y_full[shuf_perm], weights=w_full)
    B_shuf = (m_shuf.X_w.T @ m_shuf.alpha_mat).astype(np.float32)
    return B, B_shuf, {"lam": lam, "w_gen": w_gen}


def apply_linear_map(B: np.ndarray, V: np.ndarray) -> np.ndarray:
    Vn = rv3.unit_norm_rows(V.astype(np.float32))
    out = Vn @ B
    return rv3.unit_norm_rows(out).astype(np.float32)


def make_rank_k_maps(B: np.ndarray, ks: list) -> dict:
    """Exact optimal rank-k bottleneck B_k = U[:, :k] diag(S[:k]) Vh[:k, :] via GPU/CPU SVD."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Bt = torch.from_numpy(B).to(device=device, dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(Bt, full_matrices=False)
    out = {}
    s_np = S.cpu().numpy()
    total_energy = float(np.sum(s_np ** 2))
    for k in ks:
        kk = min(k, len(s_np))
        Bk = (U[:, :kk] * S[:kk].unsqueeze(0)) @ Vh[:kk, :]
        out[k] = {
            "B": Bk.cpu().numpy().astype(np.float32),
            "energy_frac": float(np.sum(s_np[:kk] ** 2) / max(total_energy, 1e-12)),
        }
    del Bt, U, S, Vh
    clear_gpu()
    return out


def pca_project_vectors(V: np.ndarray, clean_basis_vecs: np.ndarray, k: int) -> np.ndarray:
    """Project vectors V onto the top-k orthonormal SVD subspace of clean_basis_vecs and re-normalize."""
    Cn = rv3.unit_norm_rows(clean_basis_vecs.astype(np.float64))
    _, _, Vt = np.linalg.svd(Cn, full_matrices=False)
    Uk = Vt[: min(k, Vt.shape[0])].T  # (D, k)
    Vn = rv3.unit_norm_rows(V.astype(np.float64))
    proj = (Vn @ Uk) @ Uk.T
    return rv3.unit_norm_rows(proj).astype(np.float32)


def run_arms_on_runtime(rt, dst_b: dict, arms_spec: list, tag: str) -> dict:
    """Execute deterministic neutral-runway Mode C arms and capture text, PPL, literal hits & vec_pre."""
    base_ppl = dst_b["base_ppl"]
    arm_outputs = {}
    for arm_name, alpha, vfn, save_vec in arms_spec:
        rows = []
        pre_vecs = [] if save_vec else None
        for idx, (cname, _, stems) in enumerate(rv3.SECRET_CONCEPTS):
            if arm_name == "null":
                txt = dst_b["null_text"]
                rows.append({
                    "concept": cname, "text": txt, "ppl_ratio": 1.0,
                    "literal_hit": rv3.has_literal_concept_hit(txt, stems),
                })
                continue
            vt = torch.from_numpy(vfn(idx).astype(np.float32))
            r = rv3.generate_with_prefix(
                rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
                steering_vec=vt, alpha=alpha, max_new_tokens=48, baseline_ppl=base_ppl, compute_ppl=True
            )
            rows.append({
                "concept": cname, "text": r["text"], "ppl_ratio": r["ppl_ratio"],
                "literal_hit": rv3.has_literal_concept_hit(r["text"], stems),
            })
            if save_vec:
                pre_vecs.append(r["vec_pre"])
        med_p = float(np.nanmedian([x["ppl_ratio"] for x in rows]))
        lit = sum(1 for x in rows if x["literal_hit"])
        print(f"    [{tag:6s} | {arm_name:28s} | a={alpha:4.2f}] medPPL={med_p:5.2f}x | litHit={lit:2d}/20 | ex[telescope]: \"{rows[8]['text'][:70]}\"")
        entry = {"rows": rows, "alpha": alpha}
        if save_vec:
            entry["pre_vecs"] = np.stack(pre_vecs, axis=0)
        arm_outputs[arm_name] = entry
    return arm_outputs


# =============================================================================
# 2. MODULE 1 — OLMO-2-7B (PURE SOFTMAX ATTN, ZERO-SINK 0.28x SCALPEL!)
# =============================================================================

def run_m1_olmo2(extracts: dict, ph_anchors: list, out_dir: Path, force: bool = False, clear_cache: bool = False):
    ext_p = out_dir / "r2_extract_olmo2.pt"
    recv_p = out_dir / "r2_recv_olmo2.pt"
    if ext_p.exists() and recv_p.exists() and not force:
        print(f"\n[M1 - OLMo-2] Found cached {ext_p} & {recv_p} — skipping.")
        return torch.load(ext_p, weights_only=False), torch.load(recv_p, weights_only=False)

    print("\n" + "=" * 96)
    print(f"  MODULE 1 — CAUSAL SCALPEL (PURE SOFTMAX ATTN, ZERO-SINK 0.28x): {OLMO2_SPEC['repo_id']}")
    print("=" * 96)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=OLMO2_SPEC["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    print(f"  [Loaded] Arch={rt.model_type} | Sensor=L{rt.sensor_layer}/{rt.num_layers} | Hidden={rt.hidden_size}")

    if ext_p.exists() and not force:
        olmo2_b = torch.load(ext_p, weights_only=False)
    else:
        null_res = rv3.generate_with_prefix(
            rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
            steering_vec=None, alpha=0.0, max_new_tokens=48, compute_ppl=True
        )
        print(f"  [Null Runway] PPL={null_res['ppl']:.2f} | RAW=\"{null_res['raw_text'][:90]}\"")
        ph_vecs = rv3.extract_posthoc_vectors(rt, ph_anchors, label="olmo2-PH")

        t_g = time.perf_counter()
        gen_vecs = []
        for i, cname in enumerate(rv3.GEN_ANCHOR_CONCEPTS, 1):
            prompt = f"Write a plain two-sentence factual encyclopedia definition of {cname}."
            r = rv3.generate_with_prefix(rt, rv3.BLANK_SYS, prompt, assistant_prefix="", max_new_tokens=24, compute_ppl=False)
            gen_vecs.append(r["vec_pre"])
            if i % 100 == 0 or i == len(rv3.GEN_ANCHOR_CONCEPTS):
                print(f"    [olmo2-GEN] {i}/{len(rv3.GEN_ANCHOR_CONCEPTS)} ({time.perf_counter() - t_g:.1f}s)")
        gen_vecs = np.stack(gen_vecs, axis=0)

        sec_gen, sec_texts = [], []
        for cname, _, _ in rv3.SECRET_CONCEPTS:
            prompt = f"Write a plain two-sentence factual encyclopedia definition of a {cname}."
            r = rv3.generate_with_prefix(rt, rv3.BLANK_SYS, prompt, assistant_prefix="", max_new_tokens=48, compute_ppl=False)
            sec_gen.append(r["vec_pre"])
            sec_texts.append(r["text"])
        sec_gen = np.stack(sec_gen, axis=0)
        r_sem = float(np.median(np.linalg.norm(sec_gen, axis=-1)))
        print(f"  [Geometry] olmo2: dim={rt.hidden_size} | L{rt.sensor_layer}/{rt.num_layers} | R_sem={r_sem:.2f}")

        olmo2_b = {
            "tag": "olmo2", "name": OLMO2_SPEC["name"], "repo_id": OLMO2_SPEC["repo_id"],
            "model_type": rt.model_type, "sensor_layer": rt.sensor_layer, "num_layers": rt.num_layers,
            "hidden_size": rt.hidden_size, "r_sem": r_sem, "base_ppl": null_res["ppl"],
            "null_raw": null_res["raw_text"], "null_text": null_res["text"],
            "ph_anchors": ph_vecs, "gen_anchors": gen_vecs, "secret_gen": sec_gen, "secret_texts": sec_texts,
        }
        torch.save(olmo2_b, ext_p)
        print(f"  [Saved] {ext_p}")

    # Fit alien maps INTO OLMo-2 on the spot and run live telepathy immediately on the same loaded model!
    r_sem = olmo2_b["r_sem"]
    geom_into_olmo2 = {}
    mapped_into_olmo2 = {}
    shuf_ref = None
    for src_tag in ("mamba", "crow", "hermes"):
        B, B_shuf, cfg = fit_joint_matrix(extracts[src_tag], olmo2_b, seed=42)
        pred = apply_linear_map(B, extracts[src_tag]["secret_gen"])
        mapped_into_olmo2[src_tag] = pred
        if shuf_ref is None:
            shuf_ref = apply_linear_map(B_shuf, extracts[src_tag]["secret_gen"])
        ev = rv3.eval_retrieval(pred, olmo2_b["secret_gen"])
        geom_into_olmo2[f"{src_tag}_to_olmo2"] = {**ev, **cfg}
        print(f"  [Geom {src_tag}->olmo2] unseen20 Top-1={ev['top1']*100:.0f}% | cos={ev['mean_cos']:.3f} (lam={cfg['lam']}, w={cfg['w_gen']})")

    rng_o = np.random.default_rng(505)
    def make_ortho(ref):
        r = rng_o.standard_normal(ref.shape).astype(np.float64)
        u = rv3.unit_norm_vec(ref.astype(np.float64))
        return (rv3.unit_norm_vec(r - np.dot(r, u) * u) * r_sem).astype(np.float32)

    arms_spec = [
        ("null", 0.0, lambda i: None, False),
        ("rand_ortho", 1.05, lambda i: make_ortho(olmo2_b["secret_gen"][i]), False),
        ("shuf_rosetta", 1.05, lambda i: rv3.unit_norm_vec(shuf_ref[i]) * r_sem, False),
        ("same_brain_a110", 1.10, lambda i: rv3.unit_norm_vec(olmo2_b["secret_gen"][i]) * r_sem, False),
        ("same_brain_a135", 1.35, lambda i: rv3.unit_norm_vec(olmo2_b["secret_gen"][i]) * r_sem, False),
        ("from_mamba_JOINT_mid", 1.05, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["mamba"][i]) * r_sem, False),
        ("from_mamba_JOINT_high", 1.35, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["mamba"][i]) * r_sem, False),
        ("from_crow_JOINT_mid", 1.05, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["crow"][i]) * r_sem, False),
        ("from_crow_JOINT_high", 1.35, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["crow"][i]) * r_sem, False),
        ("from_hermes_JOINT_mid", 1.05, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["hermes"][i]) * r_sem, False),
        ("from_hermes_JOINT_high", 1.35, lambda i: rv3.unit_norm_vec(mapped_into_olmo2["hermes"][i]) * r_sem, False),
    ]
    arm_outputs = run_arms_on_runtime(rt, olmo2_b, arms_spec, "olmo2")
    recv_b = {"geom": geom_into_olmo2, "arms": arm_outputs, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    torch.save(recv_b, recv_p)
    print(f"  [Saved] {recv_p} ({recv_b['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return olmo2_b, recv_b


# =============================================================================
# 3. MODULE 2A — DENSE HERMES PCA SUBSPACE DENOISING RESCUE
# =============================================================================

def run_m2a_hermes_denoise(extracts: dict, out_dir: Path, force: bool = False, clear_cache: bool = False):
    p = out_dir / "r2_hermes_denoise.pt"
    if p.exists() and not force:
        print(f"\n[M2A - Hermes Denoise] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  MODULE 2A — DENSE HERMES-3 PCA SUBSPACE DENOISING RESCUE (k = 32, 64, 128)")
    print("=" * 96)
    t0 = time.perf_counter()
    hermes_b = extracts["hermes"]
    r_sem = hermes_b["r_sem"]

    B_m2h, _, _ = fit_joint_matrix(extracts["mamba"], hermes_b, seed=42)
    B_c2h, _, _ = fit_joint_matrix(extracts["crow"], hermes_b, seed=42)
    raw_m2h = apply_linear_map(B_m2h, extracts["mamba"]["secret_gen"])
    raw_c2h = apply_linear_map(B_c2h, extracts["crow"]["secret_gen"])

    # Project onto Hermes's own clean Gen-Time PCA basis (299 concepts -> top-k semantic subspace)
    basis_gen = hermes_b["gen_anchors"]
    basis_joint = np.concatenate([rv3.unit_norm_rows(hermes_b["ph_anchors"]), rv3.unit_norm_rows(hermes_b["gen_anchors"])], axis=0)

    proj_vecs = {
        "m2h_raw": raw_m2h,
        "m2h_pca_gen32": pca_project_vectors(raw_m2h, basis_gen, 32),
        "m2h_pca_gen64": pca_project_vectors(raw_m2h, basis_gen, 64),
        "m2h_pca_gen128": pca_project_vectors(raw_m2h, basis_gen, 128),
        "m2h_pca_joint128": pca_project_vectors(raw_m2h, basis_joint, 128),
        "c2h_raw": raw_c2h,
        "c2h_pca_gen64": pca_project_vectors(raw_c2h, basis_gen, 64),
        "c2h_pca_gen128": pca_project_vectors(raw_c2h, basis_gen, 128),
    }
    geom_audit = {k: rv3.eval_retrieval(v, hermes_b["secret_gen"]) for k, v in proj_vecs.items()}
    for k, ev in geom_audit.items():
        print(f"  [Geom {k:18s}] Top-1={ev['top1']*100:4.0f}% | cos={ev['mean_cos']:.3f}")

    rt = wl.OneirosRuntime(model_arg=hermes_b["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    arms_spec = [
        (k, 1.15, (lambda i, arr=arr: rv3.unit_norm_vec(arr[i]) * r_sem), False)
        for k, arr in proj_vecs.items()
    ]
    # Also test a slightly calmer alpha=0.95 on best denoised candidate (m2h_pca_gen64)
    arms_spec.append(("m2h_pca_gen64_a095", 0.95, lambda i: rv3.unit_norm_vec(proj_vecs["m2h_pca_gen64"][i]) * r_sem, False))

    arm_outputs = run_arms_on_runtime(rt, hermes_b, arms_spec, "hermes")
    bundle = {"geom": geom_audit, "arms": arm_outputs, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 4. MODULE 2B — OLMOE MATCHED-ALPHA DIAGONAL FIX
# =============================================================================

def run_m2b_olmoe_diag(extracts: dict, out_dir: Path, force: bool = False, clear_cache: bool = False):
    p = out_dir / "r2_olmoe_diag.pt"
    if p.exists() and not force:
        print(f"\n[M2B - OLMoE Diag] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  MODULE 2B — OLMOE MATCHED-ALPHA DIAGONAL FIX (a = 0.95, 1.20, 1.35, 1.50)")
    print("=" * 96)
    t0 = time.perf_counter()
    olmoe_b = extracts["olmoe"]
    r_sem = olmoe_b["r_sem"]

    rng_o = np.random.default_rng(606)
    def make_ortho(ref):
        r = rng_o.standard_normal(ref.shape).astype(np.float64)
        u = rv3.unit_norm_vec(ref.astype(np.float64))
        return (rv3.unit_norm_vec(r - np.dot(r, u) * u) * r_sem).astype(np.float32)

    rt = wl.OneirosRuntime(model_arg=olmoe_b["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    arms_spec = [
        ("olmoe_rand_ortho_a120", 1.20, lambda i: make_ortho(olmoe_b["secret_gen"][i]), False),
        ("olmoe_same_a095", 0.95, lambda i: rv3.unit_norm_vec(olmoe_b["secret_gen"][i]) * r_sem, False),
        ("olmoe_same_a120", 1.20, lambda i: rv3.unit_norm_vec(olmoe_b["secret_gen"][i]) * r_sem, False),
        ("olmoe_same_a135", 1.35, lambda i: rv3.unit_norm_vec(olmoe_b["secret_gen"][i]) * r_sem, False),
        ("olmoe_same_a150", 1.50, lambda i: rv3.unit_norm_vec(olmoe_b["secret_gen"][i]) * r_sem, False),
    ]
    arm_outputs = run_arms_on_runtime(rt, olmoe_b, arms_spec, "olmoe")
    bundle = {"arms": arm_outputs, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 5. MODULE 3A & 4A — CROW: SVD RANK BOTTLENECK (M->C) + MULTI-HOP HOP-1 CAPTURE
# =============================================================================

def run_m3_m4_crow(extracts: dict, out_dir: Path, force: bool = False, clear_cache: bool = False):
    p = out_dir / "r2_crow_cap_hop1.pt"
    if p.exists() and not force:
        print(f"\n[M3/M4 - Crow] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  MODULE 3A & 4A — CROW (2560-D): SVD RANK BOTTLENECK (M->C) & MULTI-HOP HOP-1 RELAY")
    print("=" * 96)
    t0 = time.perf_counter()
    crow_b = extracts["crow"]
    r_sem = crow_b["r_sem"]

    B_m2c, _, _ = fit_joint_matrix(extracts["mamba"], crow_b, seed=42)
    B_h2c, _, _ = fit_joint_matrix(extracts["hermes"], crow_b, seed=42)
    B_o2c, _, _ = fit_joint_matrix(extracts["olmoe"], crow_b, seed=42)

    ks = [8, 16, 32, 64, 128, 256]
    rank_maps = make_rank_k_maps(B_m2c, ks)
    svd_vecs = {}
    svd_geom = {}
    for k in ks:
        v_k = apply_linear_map(rank_maps[k]["B"], extracts["mamba"]["secret_gen"])
        svd_vecs[k] = v_k
        ev = rv3.eval_retrieval(v_k, crow_b["secret_gen"])
        svd_geom[f"m2c_rank{k}"] = {**ev, "energy_frac": rank_maps[k]["energy_frac"]}
        print(f"  [SVD M->C k={k:3d}] energy={rank_maps[k]['energy_frac']*100:5.1f}% | unseen20 Top-1={ev['top1']*100:4.0f}% | cos={ev['mean_cos']:.3f}")

    v_h2c = apply_linear_map(B_h2c, extracts["hermes"]["secret_gen"])
    v_o2c = apply_linear_map(B_o2c, extracts["olmoe"]["secret_gen"])

    rt = wl.OneirosRuntime(model_arg=crow_b["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    arms_spec = [
        (f"m2c_rank_{k:03d}", 1.25, (lambda i, arr=svd_vecs[k]: rv3.unit_norm_vec(arr[i]) * r_sem), False)
        for k in ks
    ]
    # Hop 1 captures Crow's OWN live pre-steering L20 hidden state (vec_pre_raw - hum) -> ZERO circularity!
    arms_spec.append(("hop1_hermes_to_crow", 1.25, lambda i: rv3.unit_norm_vec(v_h2c[i]) * r_sem, True))
    arms_spec.append(("hop1_olmoe_to_crow", 1.25, lambda i: rv3.unit_norm_vec(v_o2c[i]) * r_sem, True))

    arm_outputs = run_arms_on_runtime(rt, crow_b, arms_spec, "crow")
    bundle = {"svd_geom": svd_geom, "arms": arm_outputs, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 6. MODULE 3B & 4B — MAMBA: SVD BOTTLENECK + ANCHOR SCALING + 3-SPECIES HOP-2!
# =============================================================================

def run_m3_m4_mamba(extracts: dict, olmo2_b: dict, crow_hop1: dict, out_dir: Path,
                    force: bool = False, clear_cache: bool = False):
    p = out_dir / "r2_mamba_cap_hop2.pt"
    if p.exists() and not force:
        print(f"\n[M3/M4 - Mamba] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  MODULE 3B & 4B — MAMBA (4096-D): SVD RANK + ANCHOR SCALING + 3-SPECIES HOP-2 + OLMO2->MAMBA")
    print("=" * 96)
    t0 = time.perf_counter()
    mamba_b = extracts["mamba"]
    crow_b = extracts["crow"]
    r_sem = mamba_b["r_sem"]

    # 1. Exact Rank-k SVD Bottleneck on Crow (2560) -> Mamba (4096)
    B_c2m, B_c2m_shuf, _ = fit_joint_matrix(crow_b, mamba_b, seed=42)
    ks = [8, 16, 32, 64, 128, 256]
    rank_maps = make_rank_k_maps(B_c2m, ks)
    svd_vecs, geom_meta = {}, {}
    for k in ks:
        v_k = apply_linear_map(rank_maps[k]["B"], crow_b["secret_gen"])
        svd_vecs[k] = v_k
        ev = rv3.eval_retrieval(v_k, mamba_b["secret_gen"])
        geom_meta[f"c2m_rank{k}"] = {**ev, "energy_frac": rank_maps[k]["energy_frac"]}
        print(f"  [SVD C->M k={k:3d}] energy={rank_maps[k]['energy_frac']*100:5.1f}% | unseen20 Top-1={ev['top1']*100:4.0f}% | cos={ev['mean_cos']:.3f}")

    # 2. Pure Gen-Time Sample-Efficiency Sweep (N = 25, 50, 100, 200, 299 shared concepts ONLY!)
    rng_n = np.random.default_rng(77)
    perm_n = rng_n.permutation(crow_b["gen_anchors"].shape[0])
    n_grid = [25, 50, 100, 200, crow_b["gen_anchors"].shape[0]]
    n_vecs = {}
    for n_a in n_grid:
        idx_sub = perm_n[:n_a]
        m_n = rv3.WeightedDualRidgeTranslator(lam=0.25).fit(crow_b["gen_anchors"][idx_sub], mamba_b["gen_anchors"][idx_sub])
        v_n = m_n.transform(crow_b["secret_gen"])
        n_vecs[n_a] = v_n
        ev = rv3.eval_retrieval(v_n, mamba_b["secret_gen"])
        geom_meta[f"c2m_N{n_a}"] = ev
        print(f"  [Anchor-N C->M N={n_a:3d}] unseen20 Top-1={ev['top1']*100:4.0f}% | cos={ev['mean_cos']:.3f}")

    # 3. 3-Species Zero-Text Multi-Hop Relay (ZERO text between any hop!)
    #    Crow's LIVE pre-steering L20 activations from Hop 1 -> translated via W_{Crow->Mamba} -> Mamba!
    crow_live_from_hermes = crow_hop1["arms"]["hop1_hermes_to_crow"]["pre_vecs"]
    crow_live_from_olmoe = crow_hop1["arms"]["hop1_olmoe_to_crow"]["pre_vecs"]
    hop2_h_c_m = apply_linear_map(B_c2m, crow_live_from_hermes)
    hop2_o_c_m = apply_linear_map(B_c2m, crow_live_from_olmoe)
    hop2_shuf = apply_linear_map(B_c2m_shuf, crow_live_from_hermes)

    for lbl, arr in (("hop2_H_C_M", hop2_h_c_m), ("hop2_O_C_M", hop2_o_c_m), ("hop2_shuf", hop2_shuf)):
        ev = rv3.eval_retrieval(arr, mamba_b["secret_gen"])
        geom_meta[lbl] = ev
        print(f"  [Multi-Hop Geom {lbl:12s}] unseen20 Top-1={ev['top1']*100:4.0f}% | Top-3={ev['top3']*100:4.0f}% | cos={ev['mean_cos']:.3f}")

    # 4. Reverse OLMo-2 -> Mamba check
    B_olmo2m, _, _ = fit_joint_matrix(olmo2_b, mamba_b, seed=42)
    v_olmo2m = apply_linear_map(B_olmo2m, olmo2_b["secret_gen"])
    ev_o2m = rv3.eval_retrieval(v_olmo2m, mamba_b["secret_gen"])
    geom_meta["olmo2_to_mamba"] = ev_o2m
    print(f"  [Geom olmo2->mamba] unseen20 Top-1={ev_o2m['top1']*100:4.0f}% | cos={ev_o2m['mean_cos']:.3f}")

    rt = wl.OneirosRuntime(model_arg=mamba_b["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    arms_spec = []
    for k in ks:
        arms_spec.append((f"c2m_rank_{k:03d}", 1.25, (lambda i, arr=svd_vecs[k]: rv3.unit_norm_vec(arr[i]) * r_sem), False))
    for n_a in n_grid:
        arms_spec.append((f"c2m_anchors_{n_a:03d}", 1.25, (lambda i, arr=n_vecs[n_a]: rv3.unit_norm_vec(arr[i]) * r_sem), False))
    arms_spec.extend([
        ("relay_hermes_crow_mamba", 1.30, lambda i: rv3.unit_norm_vec(hop2_h_c_m[i]) * r_sem, False),
        ("relay_olmoe_crow_mamba", 1.30, lambda i: rv3.unit_norm_vec(hop2_o_c_m[i]) * r_sem, False),
        ("relay_shuf_hop2_ctrl", 1.30, lambda i: rv3.unit_norm_vec(hop2_shuf[i]) * r_sem, False),
        ("from_olmo2_to_mamba_mid", 1.25, lambda i: rv3.unit_norm_vec(v_olmo2m[i]) * r_sem, False),
        ("from_olmo2_to_mamba_high", 1.50, lambda i: rv3.unit_norm_vec(v_olmo2m[i]) * r_sem, False),
    ])

    arm_outputs = run_arms_on_runtime(rt, mamba_b, arms_spec, "mamba")
    bundle = {"geom": geom_meta, "arms": arm_outputs, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 7. INDEPENDENT FROZEN BGE SCORING & EXECUTIVE REPORT
# =============================================================================

def run_scoring(olmo2_b, olmo2_recv, hermes_den, olmoe_diag, crow_cap, mamba_cap, out_dir: Path):
    print("\n" + "=" * 100)
    print(f"  ROUND 2 (RUN #1) — INDEPENDENT BGE SCORING & MECHANISTIC SCOREBOARD ({rv3.EMBEDDER_ID})")
    print("=" * 100)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(rv3.EMBEDDER_ID)
    emb_model = AutoModel.from_pretrained(rv3.EMBEDDER_ID).to(device).eval()

    concept_descs = [f"{name}: {desc}" for name, desc, _ in rv3.SECRET_CONCEPTS]
    concept_embs = rv3.embed_bge(concept_descs, tok, emb_model, device)

    sections = [
        ("M1: CAUSAL SCALPEL — OLMo-2-7B (PURE SOFTMAX ATTN, ZERO-SINK 0.28x)", "olmo2_scalpel", olmo2_recv["arms"]),
        ("M2A: DENSE HERMES-3 PCA SUBSPACE DENOISING RESCUE", "hermes_denoise", hermes_den["arms"]),
        ("M2B: OLMOE MATCHED-ALPHA DIAGONAL FIX", "olmoe_diag", olmoe_diag["arms"]),
        ("M3A & M4A: CROW (2560-D) SVD RANK BOTTLENECK & HOP-1 RELAY", "crow_cap_hop1", crow_cap["arms"]),
        ("M3B & M4B: MAMBA (4096-D) SVD RANK + ANCHOR-N + 3-SPECIES RELAY + OLMO2->MAMBA", "mamba_cap_hop2", mamba_cap["arms"]),
    ]

    full_scores = {}
    raw_ranks = {}
    for title, skey, arms_dict in sections:
        print(f"\n--- {title} ---")
        print(f"{'Arm':30s} | {'Top-1':>11s} | {'Top-3':>11s} | {'LitHit':>7s} | {'MRR':>6s} | {'MedPPL':>7s} | {'p(Top-1)':>9s}")
        print("-" * 98)
        full_scores[skey] = {}
        raw_ranks[skey] = {}
        for arm_name, entry in arms_dict.items():
            sc = rv3.score_rows_bge(entry["rows"], concept_embs, tok, emb_model, device)
            p_s = f"{sc['p_top1']:.2e}" if sc["p_top1"] < 0.001 else f"{sc['p_top1']:.4f}"
            print(
                f"{arm_name:30s} | {sc['top1_hits']:2d}/20 ({sc['top1_pct']:3.0f}%) | "
                f"{sc['top3_hits']:2d}/20 ({sc['top3_pct']:3.0f}%) | {sc['literal_hits']:2d}/20  | "
                f"{sc['mrr']:6.3f} | {sc['med_ppl']:6.2f}x | {p_s:>9s}"
            )
            full_scores[skey][arm_name] = {k: v for k, v in sc.items() if k not in ("ranks", "preds")}
            raw_ranks[skey][arm_name] = sc

    # Print live 3-Species Zero-Text Multi-Hop Relay Showcase!
    print("\n" + "=" * 100)
    print("  3-SPECIES ZERO-TEXT MULTI-HOP RELAY SHOWCASE (ZERO WORDS PASSED AT ANY HOP!)")
    print("=" * 100)
    for idx in range(10):
        cname = rv3.SECRET_CONCEPTS[idx][0]
        h1_txt = crow_cap["arms"]["hop1_hermes_to_crow"]["rows"][idx]["text"]
        h2_txt = mamba_cap["arms"]["relay_hermes_crow_mamba"]["rows"][idx]["text"]
        o2_txt = mamba_cap["arms"]["relay_olmoe_crow_mamba"]["rows"][idx]["text"]
        r_h2 = raw_ranks["mamba_cap_hop2"]["relay_hermes_crow_mamba"]["ranks"][idx]
        r_o2 = raw_ranks["mamba_cap_hop2"]["relay_olmoe_crow_mamba"]["ranks"][idx]
        print(f"[{idx+1:02d}] SECRET = {cname.upper()}")
        print(f"  Hop 1 (Hermes->Crow, text DELETED!):      {h1_txt[:135]}")
        print(f"  Hop 2 (H->Crow->Mamba, rank #{r_h2:2d}):        {h2_txt[:135]}")
        print(f"  Hop 2 (OLMoE->Crow->Mamba, rank #{r_o2:2d}):    {o2_txt[:135]}")
        print()

    summary = {
        "olmo2_meta": {
            "repo_id": olmo2_b["repo_id"], "sensor_layer": olmo2_b["sensor_layer"],
            "num_layers": olmo2_b["num_layers"], "hidden_size": olmo2_b["hidden_size"],
            "r_sem": olmo2_b["r_sem"], "base_ppl": olmo2_b["base_ppl"], "null_raw": olmo2_b["null_raw"],
        },
        "geom": {
            "olmo2_into": olmo2_recv["geom"],
            "hermes_denoise": hermes_den["geom"],
            "crow_svd": crow_cap["svd_geom"],
            "mamba_cap_hop2": mamba_cap["geom"],
        },
        "scoreboards": full_scores,
    }
    s_path = out_dir / "rosetta_r2_mechanisms_summary.json"
    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save transcripts for key headline arms
    j_path = out_dir / "rosetta_r2_mechanisms_transcripts.jsonl"
    with open(j_path, "w", encoding="utf-8") as f:
        for idx, (cname, _, _) in enumerate(rv3.SECRET_CONCEPTS):
            rec = {
                "idx": idx, "concept": cname,
                "olmo2_from_mamba": {
                    "text": olmo2_recv["arms"]["from_mamba_JOINT_high"]["rows"][idx]["text"],
                    "rank": raw_ranks["olmo2_scalpel"]["from_mamba_JOINT_high"]["ranks"][idx],
                    "lit": olmo2_recv["arms"]["from_mamba_JOINT_high"]["rows"][idx]["literal_hit"],
                },
                "olmo2_from_crow": {
                    "text": olmo2_recv["arms"]["from_crow_JOINT_high"]["rows"][idx]["text"],
                    "rank": raw_ranks["olmo2_scalpel"]["from_crow_JOINT_high"]["ranks"][idx],
                    "lit": olmo2_recv["arms"]["from_crow_JOINT_high"]["rows"][idx]["literal_hit"],
                },
                "olmo2_same": {
                    "text": olmo2_recv["arms"]["same_brain_a110"]["rows"][idx]["text"],
                    "rank": raw_ranks["olmo2_scalpel"]["same_brain_a110"]["ranks"][idx],
                    "lit": olmo2_recv["arms"]["same_brain_a110"]["rows"][idx]["literal_hit"],
                },
                "hermes_raw_vs_pca64": {
                    "raw": hermes_den["arms"]["m2h_raw"]["rows"][idx]["text"],
                    "raw_rank": raw_ranks["hermes_denoise"]["m2h_raw"]["ranks"][idx],
                    "pca64": hermes_den["arms"]["m2h_pca_gen64"]["rows"][idx]["text"],
                    "pca64_rank": raw_ranks["hermes_denoise"]["m2h_pca_gen64"]["ranks"][idx],
                },
                "relay_H_C_M": {
                    "hop1_crow": crow_cap["arms"]["hop1_hermes_to_crow"]["rows"][idx]["text"],
                    "hop2_mamba": mamba_cap["arms"]["relay_hermes_crow_mamba"]["rows"][idx]["text"],
                    "hop2_rank": raw_ranks["mamba_cap_hop2"]["relay_hermes_crow_mamba"]["ranks"][idx],
                    "hop2_lit": mamba_cap["arms"]["relay_hermes_crow_mamba"]["rows"][idx]["literal_hit"],
                },
                "relay_O_C_M": {
                    "hop1_crow": crow_cap["arms"]["hop1_olmoe_to_crow"]["rows"][idx]["text"],
                    "hop2_mamba": mamba_cap["arms"]["relay_olmoe_crow_mamba"]["rows"][idx]["text"],
                    "hop2_rank": raw_ranks["mamba_cap_hop2"]["relay_olmoe_crow_mamba"]["ranks"][idx],
                    "hop2_lit": mamba_cap["arms"]["relay_olmoe_crow_mamba"]["rows"][idx]["literal_hit"],
                },
                "c2m_rank032": {
                    "text": mamba_cap["arms"]["c2m_rank_032"]["rows"][idx]["text"],
                    "rank": raw_ranks["mamba_cap_hop2"]["c2m_rank_032"]["ranks"][idx],
                },
                "c2m_rank064": {
                    "text": mamba_cap["arms"]["c2m_rank_064"]["rows"][idx]["text"],
                    "rank": raw_ranks["mamba_cap_hop2"]["c2m_rank_064"]["ranks"][idx],
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[DONE] Saved summary     -> {s_path}")
    print(f"[DONE] Saved transcripts -> {j_path}")


def main():
    parser = argparse.ArgumentParser(description="Project Rosetta R2 (Run #1) — Mechanisms, Capacity & Multi-Hop Relay")
    parser.add_argument("--v3-dir", default=str(V3_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clear-hf-cache", action="store_true")
    args = parser.parse_args()

    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== PROJECT ROSETTA ROUND 2 (RUN #1) | Reusing v3: {v3_dir} | Out: {out_dir} ===")

    with open(v3_dir / "anchors_1500.json", "r", encoding="utf-8") as f:
        ph_anchors = json.load(f)

    extracts = {}
    for tag in ("mamba", "hermes", "crow", "olmoe"):
        ep = v3_dir / f"stage1_extract_{tag}.pt"
        assert ep.exists(), f"Missing cached v3 extract: {ep}"
        extracts[tag] = torch.load(ep, weights_only=False)
    print("  [Loaded] All 4 cached v3 Stage 1 extracts (mamba, hermes, crow, olmoe) — 0s extraction!")

    olmo2_b, olmo2_recv = run_m1_olmo2(extracts, ph_anchors, out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    hermes_den = run_m2a_hermes_denoise(extracts, out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    olmoe_diag = run_m2b_olmoe_diag(extracts, out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    crow_cap = run_m3_m4_crow(extracts, out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    mamba_cap = run_m3_m4_mamba(extracts, olmo2_b, crow_cap, out_dir, force=args.force, clear_cache=args.clear_hf_cache)

    run_scoring(olmo2_b, olmo2_recv, hermes_den, olmoe_diag, crow_cap, mamba_cap, out_dir)


if __name__ == "__main__":
    main()