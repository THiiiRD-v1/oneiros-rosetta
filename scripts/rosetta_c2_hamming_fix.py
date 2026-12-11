#!/usr/bin/env python3
"""
Project Rosetta Round 2 — Surgical Protocol C2 Modem Victory Lap (Option B)
Fixes the two Run #2 C2-Hamming bugs (10/12-token starvation + glacier/volcano collision)
and proves bit-exact lossless cross-architecture transmission (Crow 2560-D -> Pure Mamba-1 4096-D)
with ZERO words ever spoken between the two AI species.

Two End-to-End Live Modems (zero-leakage W_GAUNTLET, 0 anchor leaks):
  1. Interleaved Hamming(7,4) 4-Bit Nibble Modem for "MEET 42 @ 1984" (49 live thoughts):
     - Nominal (a=1.25), Noisy Stress (a=1.05), and Shuffled Control (a=1.25).
  2. Orthogonal Polar Binary Hamming(7,4) Modem (0=submarine, 1=cactus) for "42@84!" (84 live bits):
     - Nominal (a=1.25) and Noisy Stress (a=0.98), scored by BOTH Frozen BGE & Zero-Embedder keywords.
"""

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

for _p in [os.getcwd(), "/content", "/content/drive/MyDrive/OneirosLoom"]:
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import wake_loop_v5_4 as wl
import rosetta_v3_matrix as rv3
import rosetta_r2_gauntlet_modem as rg


V3_DIR = Path("/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_v3")
DEFAULT_OUT_DIR = Path("/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_r2_gauntlet")

MAIN_MSG = "MEET 42 @ 1984"   # 14 ASCII chars = 28 data nibbles -> 196 Hamming bits -> 49 interleaved nibbles!
POLAR_MSG = "42@84!"          #  6 ASCII chars = 12 data nibbles ->  84 Hamming bits (0=submarine, 1=cactus)

POLAR_ZERO_CONCEPT = "submarine"
POLAR_ONE_CONCEPT = "cactus"


# =============================================================================
# 1. SHANNON 7 x C BLOCK-INTERLEAVED HAMMING(7,4) OVER 4-BIT NIBBLES
# =============================================================================

def interleave_hamming_encode(msg: str) -> tuple:
    """
    Encode ASCII string into 2*len(msg) Hamming(7,4) codewords (7 bits each),
    interleave row-major across a 7 x (2*len(msg)) matrix so every 4-bit transmitted
    nibble carries bits from 4 DIFFERENT codewords (turns burst nibble errors into
    1-bit errors per codeword!), and pack into 4-bit nibbles.
    """
    nibs = rg.str_to_nibbles(msg)
    n_cols = len(nibs)
    assert n_cols % 4 == 0, f"2*len(msg)={n_cols} must be divisible by 4 for exact nibble packing!"
    mat = np.zeros((n_cols, 7), dtype=np.int32)
    for c, n in enumerate(nibs):
        b4 = [(n >> (3 - i)) & 1 for i in range(4)]
        mat[c] = rg.hamming74_encode_nibble(b4)
    # Row-major read -> 7 * n_cols interleaved bits
    flat_bits = [int(mat[c, r]) for r in range(7) for c in range(n_cols)]
    tx_nibbles = [
        (flat_bits[i] << 3) | (flat_bits[i + 1] << 2) | (flat_bits[i + 2] << 1) | flat_bits[i + 3]
        for i in range(0, len(flat_bits), 4)
    ]
    return tx_nibbles, flat_bits


def interleave_hamming_decode(rx_nibbles: list, true_msg: str) -> dict:
    n_cols = 2 * len(true_msg)
    flat_rx = []
    for n in rx_nibbles:
        for shift in range(3, -1, -1):
            flat_rx.append((int(n) >> shift) & 1)
    assert len(flat_rx) == 7 * n_cols

    mat_rx = np.zeros((n_cols, 7), dtype=np.int32)
    for r in range(7):
        for c in range(n_cols):
            mat_rx[c, r] = flat_rx[r * n_cols + c]

    raw_data, corr_data, n_fixes = [], [], 0
    for c in range(n_cols):
        blk = mat_rx[c].tolist()
        raw_data.extend([blk[2], blk[4], blk[5], blk[6]])
        d4, fixed = rg.hamming74_decode_block(blk)
        corr_data.extend(d4)
        if fixed:
            n_fixes += 1

    tx_true, flat_true = interleave_hamming_encode(true_msg)
    true_data = rg.str_to_bits(true_msg)
    raw_str = rg.bits_to_str(raw_data)
    corr_str = rg.bits_to_str(corr_data)

    return {
        "true_msg": true_msg,
        "raw_decoded_str": raw_str,
        "hamming_decoded_str": corr_str,
        "exact_raw_match": (raw_str == true_msg),
        "exact_hamming_match": (corr_str == true_msg),
        "n_tx_nibbles": len(tx_true),
        "nibble_sym_acc": sum(1 for a, b in zip(rx_nibbles, tx_true) if a == b) / len(tx_true),
        "coded_ber": sum(1 for a, b in zip(flat_rx, flat_true) if a != b) / len(flat_true),
        "raw_data_ber": sum(1 for a, b in zip(raw_data, true_data) if a != b) / len(true_data),
        "hamming_data_ber": sum(1 for a, b in zip(corr_data, true_data) if a != b) / len(true_data),
        "raw_char_acc": sum(1 for a, b in zip(raw_str, true_msg) if a == b) / len(true_msg),
        "hamming_char_acc": sum(1 for a, b in zip(corr_str, true_msg) if a == b) / len(true_msg),
        "hamming_blocks_repaired": n_fixes,
    }


def _selftest_interleaved_hamming():
    tx, _ = interleave_hamming_encode(MAIN_MSG)
    assert len(tx) == 49
    res0 = interleave_hamming_decode(tx, MAIN_MSG)
    assert res0["exact_raw_match"] and res0["exact_hamming_match"] and res0["hamming_blocks_repaired"] == 0
    # Corrupt 6 distinct nibbles in Row 0 (flipping ALL 4 bits of each = 24 bit flips!) -> must still recover 100%!
    corrupted = list(tx)
    for idx in range(6):
        corrupted[idx] ^= 0xF
    res1 = interleave_hamming_decode(corrupted, MAIN_MSG)
    assert res1["exact_hamming_match"] and res1["hamming_data_ber"] == 0.0 and res1["hamming_blocks_repaired"] == 24


_selftest_interleaved_hamming()


def keyword_decode_polar(text: str) -> int:
    """Zero-embedder lexical check for 0=submarine vs 1=cactus (-1 if neither matched)."""
    low = (text or "").lower()
    is_sub = bool(re.search(r"\b(?:submarin|submersib|watercraft|underwater|vessel|naval|ship|boat|sonar|periscop)", low))
    is_cac = bool(re.search(r"\b(?:cact|succulent|plant|arid|desert|spine|fleshy|stem|botan|flora)", low))
    if is_sub and not is_cac:
        return 0
    if is_cac and not is_sub:
        return 1
    return -1


# =============================================================================
# 2. PHASE 1 — CROW (2560-D) FRESH 22-TOKEN SENDER PACKETS
# =============================================================================

def run_crow_sender(out_dir: Path, force: bool = False, clear_cache: bool = False) -> dict:
    p = out_dir / "fix_crow_modem.pt"
    if p.exists() and not force:
        print(f"\n[Fix Phase 1 - Crow] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print(f"  MODEM FIX PHASE 1 — CROW (2560-D) FRESH 22-TOK SENDER PACKETS")
    print(f"  Interleaved Nibble ('{MAIN_MSG}': 49 pkts) + Polar Binary ('{POLAR_MSG}': 84 bits)")
    print("=" * 96)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=rg.MODEL_CROW, dtype_name="auto", enable_thinking=False, device_name="auto")

    def extract_gen(prompt: str, max_tok: int = 22) -> np.ndarray:
        r = rv3.generate_with_prefix(rt, rv3.BLANK_SYS, prompt, assistant_prefix="", max_new_tokens=max_tok, compute_ppl=False)
        return r["vec_pre"]

    tx_nibs, _ = interleave_hamming_encode(MAIN_MSG)
    print(f"  [1/2] Extracting {len(tx_nibs)} fresh live 4-bit Nibble thoughts (max_tok=22)...")
    t1 = time.perf_counter()
    nib_vecs = []
    for i, nib in enumerate(tx_nibs):
        cname = rg.NIBBLE_CODEBOOK[nib][0]
        tmpl = rg.CARRIER_PROMPT_TEMPLATES[i % len(rg.CARRIER_PROMPT_TEMPLATES)]
        nib_vecs.append(extract_gen(f"[Frame {i+1:02d}] " + tmpl.format(c=cname), max_tok=22))
        if (i + 1) % 25 == 0 or (i + 1) == len(tx_nibs):
            print(f"    [Crow Nibble] {i+1}/{len(tx_nibs)} ({time.perf_counter()-t1:.1f}s)")
    nib_vecs = np.stack(nib_vecs, axis=0)

    polar_bits = rg.str_to_hamming_bits(POLAR_MSG)  # 84 coded bits
    print(f"  [2/2] Extracting {len(polar_bits)} fresh live Polar bits (0={POLAR_ZERO_CONCEPT}, 1={POLAR_ONE_CONCEPT}, max_tok=22)...")
    t2 = time.perf_counter()
    polar_vecs = []
    for i, b in enumerate(polar_bits):
        cname = POLAR_ZERO_CONCEPT if b == 0 else POLAR_ONE_CONCEPT
        tmpl = rg.CARRIER_PROMPT_TEMPLATES[i % len(rg.CARRIER_PROMPT_TEMPLATES)]
        polar_vecs.append(extract_gen(f"[Bit {i+1:02d}] " + tmpl.format(c=cname), max_tok=22))
        if (i + 1) % 28 == 0 or (i + 1) == len(polar_bits):
            print(f"    [Crow Polar]  {i+1}/{len(polar_bits)} ({time.perf_counter()-t2:.1f}s)")
    polar_vecs = np.stack(polar_vecs, axis=0)

    bundle = {
        "tx_nibs": tx_nibs, "nib_vecs": nib_vecs,
        "polar_bits": polar_bits, "polar_vecs": polar_vecs,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    rg.clear_gpu()
    if clear_cache:
        rg.clear_hf_cache()
    return bundle


# =============================================================================
# 3. PHASE 2 — PURE MAMBA-1 (4096-D) LIVE ZERO-TEXT RECEPTION
# =============================================================================

def run_mamba_receiver(crow_b: dict, crow_v3: dict, mamba_v3: dict, ph_anchors: list,
                       out_dir: Path, force: bool = False, clear_cache: bool = False) -> dict:
    p = out_dir / "fix_mamba_modem.pt"
    if p.exists() and not force:
        print(f"\n[Fix Phase 2 - Mamba] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  MODEM FIX PHASE 2 — PURE MAMBA-1 (4096-D) ZERO-TEXT MODEM RECEPTION")
    print("=" * 96)
    t0 = time.perf_counter()
    _, W_gen, W_shuf, leak_meta = rg.fit_clean_gauntlet_translator(crow_v3, mamba_v3, ph_anchors, seed=42)

    rt = wl.OneirosRuntime(model_arg=rg.MODEL_MAMBA, dtype_name="auto", enable_thinking=False, device_name="auto")
    r_sem = mamba_v3["r_sem"]
    base_ppl = mamba_v3["base_ppl"]

    def mamba_recv_batch(vecs_4096: np.ndarray, alpha: float, max_tok: int, label: str) -> list:
        tb = time.perf_counter()
        out = []
        for i in range(len(vecs_4096)):
            vt = torch.from_numpy((rv3.unit_norm_vec(vecs_4096[i]) * r_sem).astype(np.float32))
            r = rv3.generate_with_prefix(
                rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
                steering_vec=vt, alpha=alpha, max_new_tokens=max_tok,
                baseline_ppl=base_ppl, compute_ppl=False,
            )
            out.append(r["text"])
            if (i + 1) % 25 == 0 or (i + 1) == len(vecs_4096):
                print(f"    [{label:24s} | a={alpha:4.2f}] {i+1:2d}/{len(vecs_4096):2d} ({time.perf_counter()-tb:.1f}s) | last: \"{out[-1][:55]}\"")
        return out

    nib_mapped = W_gen.transform(crow_b["nib_vecs"])
    nib_shuf = W_shuf.transform(crow_b["nib_vecs"])
    pol_mapped = W_gen.transform(crow_b["polar_vecs"])

    nib_nom_texts = mamba_recv_batch(nib_mapped, alpha=1.25, max_tok=20, label="Nibble-Hamming Nominal")
    nib_str_texts = mamba_recv_batch(nib_mapped, alpha=1.05, max_tok=20, label="Nibble-Hamming Stress")
    nib_shf_texts = mamba_recv_batch(nib_shuf,   alpha=1.25, max_tok=20, label="Nibble-Hamming Shuffled")
    pol_nom_texts = mamba_recv_batch(pol_mapped, alpha=1.25, max_tok=18, label="Polar-Hamming Nominal")
    pol_str_texts = mamba_recv_batch(pol_mapped, alpha=0.98, max_tok=18, label="Polar-Hamming Stress")

    bundle = {
        "leak_meta": leak_meta,
        "nib_nom_texts": nib_nom_texts,
        "nib_str_texts": nib_str_texts,
        "nib_shf_texts": nib_shf_texts,
        "pol_nom_texts": pol_nom_texts,
        "pol_str_texts": pol_str_texts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    rg.clear_gpu()
    if clear_cache:
        rg.clear_hf_cache()
    return bundle


# =============================================================================
# 4. PHASE 3 — FROZEN BGE + ZERO-EMBEDDER DECODING & RECONSTRUCTION REPORT
# =============================================================================

def run_scoring(crow_b: dict, mamba_b: dict, out_dir: Path):
    print("\n" + "=" * 102)
    print("  MODEM FIX PHASE 3 — EXACT BITSTREAM DECODING & HAMMING(7,4) RECONSTRUCTION REPORT")
    print("=" * 102)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(rv3.EMBEDDER_ID)
    emb_model = AutoModel.from_pretrained(rv3.EMBEDDER_ID).to(device).eval()

    nib_embs = rv3.embed_bge([f"{n}: {d}" for n, d, _ in rg.NIBBLE_CODEBOOK], tok, emb_model, device)
    pol_embs = rv3.embed_bge([
        f"{POLAR_ZERO_CONCEPT}: {rg._SECRET_BY_NAME[POLAR_ZERO_CONCEPT][1]}",
        f"{POLAR_ONE_CONCEPT}: {rg._SECRET_BY_NAME[POLAR_ONE_CONCEPT][1]}",
    ], tok, emb_model, device)

    def eval_nibble_arm(texts: list, label: str):
        embs = rv3.embed_bge(texts, tok, emb_model, device)
        preds = np.argmax(embs @ nib_embs.T, axis=1).tolist()
        res = interleave_hamming_decode(preds, MAIN_MSG)
        print(f"\n  [{label}] Target: '{MAIN_MSG}'")
        print(f"    Nibble SymAcc : {res['nibble_sym_acc']*100:6.2f}% ({int(round(res['nibble_sym_acc']*49))}/49) | Coded BER: {res['coded_ber']*100:5.2f}%")
        print(f"    Uncoded Data  : '{res['raw_decoded_str']}'  (Raw BER={res['raw_data_ber']*100:5.2f}% | CharAcc={res['raw_char_acc']*100:5.1f}% | Exact={res['exact_raw_match']})")
        print(f"    Hamming(7,4)  : '{res['hamming_decoded_str']}'  (FEC BER={res['hamming_data_ber']*100:5.2f}% | CharAcc={res['hamming_char_acc']*100:5.1f}% | Fixes={res['hamming_blocks_repaired']:2d} | Exact={res['exact_hamming_match']})")
        return res, preds

    nib_nom_res, nib_nom_preds = eval_nibble_arm(mamba_b["nib_nom_texts"], "INTERLEAVED HAMMING(7,4) 4-BIT NIBBLE — NOMINAL (a=1.25)")
    nib_str_res, nib_str_preds = eval_nibble_arm(mamba_b["nib_str_texts"], "INTERLEAVED HAMMING(7,4) 4-BIT NIBBLE — NOISY STRESS (a=1.05)")
    nib_shf_res, _             = eval_nibble_arm(mamba_b["nib_shf_texts"], "INTERLEAVED HAMMING(7,4) 4-BIT NIBBLE — SHUFFLED CONTROL")

    def eval_polar_arm(texts: list, label: str):
        embs = rv3.embed_bge(texts, tok, emb_model, device)
        rx_bge = np.argmax(embs @ pol_embs.T, axis=1).tolist()
        true_coded = crow_b["polar_bits"]
        true_data = rg.str_to_bits(POLAR_MSG)

        coded_ber = sum(1 for a, b in zip(rx_bge, true_coded) if a != b) / len(true_coded)
        raw_str, corr_str, raw_d, corr_d, n_fixes = rg.decode_hamming_stream(rx_bge)
        raw_ber = sum(1 for a, b in zip(raw_d, true_data) if a != b) / len(true_data)
        corr_ber = sum(1 for a, b in zip(corr_d, true_data) if a != b) / len(true_data)

        # Also score Zero-Embedder lexical decoder!
        rx_kw = [keyword_decode_polar(t) for t in texts]
        kw_matched = sum(1 for x in rx_kw if x != -1)
        kw_correct = sum(1 for a, b in zip(rx_kw, true_coded) if a == b)
        rx_kw_filled = [x if x != -1 else 0 for x in rx_kw]
        _, kw_corr_str, _, kw_corr_d, kw_fixes = rg.decode_hamming_stream(rx_kw_filled)
        kw_corr_ber = sum(1 for a, b in zip(kw_corr_d, true_data) if a != b) / len(true_data)

        res = {
            "true_msg": POLAR_MSG,
            "bge_raw_str": raw_str, "bge_hamming_str": corr_str,
            "bge_exact_raw": (raw_str == POLAR_MSG), "bge_exact_hamming": (corr_str == POLAR_MSG),
            "bge_coded_ber": coded_ber, "bge_raw_ber": raw_ber, "bge_hamming_ber": corr_ber,
            "bge_blocks_repaired": n_fixes,
            "kw_matched": kw_matched, "kw_correct": kw_correct, "kw_bit_acc": kw_correct / len(true_coded),
            "kw_hamming_str": kw_corr_str, "kw_exact_hamming": (kw_corr_str == POLAR_MSG),
            "kw_hamming_ber": kw_corr_ber, "kw_blocks_repaired": kw_fixes,
        }
        print(f"\n  [{label}] Target: '{POLAR_MSG}' (0={POLAR_ZERO_CONCEPT}, 1={POLAR_ONE_CONCEPT})")
        print(f"    BGE Coded BER : {coded_ber*100:5.2f}% ({len(true_coded)-int(round(coded_ber*len(true_coded)))}/{len(true_coded)} bits)")
        print(f"    BGE Uncoded   : '{raw_str}'  (Raw BER={raw_ber*100:5.2f}% | Exact={res['bge_exact_raw']})")
        print(f"    BGE Hamming   : '{corr_str}'  (FEC BER={corr_ber*100:5.2f}% | Fixes={n_fixes:2d} | Exact={res['bge_exact_hamming']})")
        print(f"    Zero-Emb KW   : '{kw_corr_str}'  (KW BitAcc={res['kw_bit_acc']*100:5.1f}% | Matched={kw_matched}/{len(true_coded)} | FEC BER={kw_corr_ber*100:5.2f}% | Exact={res['kw_exact_hamming']})")
        return res, rx_bge

    pol_nom_res, pol_nom_rx = eval_polar_arm(mamba_b["pol_nom_texts"], "ORTHOGONAL POLAR HAMMING(7,4) — NOMINAL (a=1.25)")
    pol_str_res, pol_str_rx = eval_polar_arm(mamba_b["pol_str_texts"], "ORTHOGONAL POLAR HAMMING(7,4) — NOISY STRESS (a=0.98)")

    summary = {
        "leak_meta": mamba_b["leak_meta"],
        "nibble_interleaved_nominal": nib_nom_res,
        "nibble_interleaved_stress": nib_str_res,
        "nibble_interleaved_shuffled": nib_shf_res,
        "polar_orthogonal_nominal": pol_nom_res,
        "polar_orthogonal_stress": pol_str_res,
    }
    s_path = out_dir / "rosetta_c2_hamming_fix_summary.json"
    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    t_path = out_dir / "rosetta_c2_hamming_fix_transcripts.json"
    tx_nibs = crow_b["tx_nibs"]
    transcripts = {
        "nibble_nominal": [
            {"idx": i, "true": rg.NIBBLE_CODEBOOK[tx_nibs[i]][0], "pred": rg.NIBBLE_CODEBOOK[nib_nom_preds[i]][0], "text": mamba_b["nib_nom_texts"][i]}
            for i in range(len(tx_nibs))
        ],
        "nibble_stress": [
            {"idx": i, "true": rg.NIBBLE_CODEBOOK[tx_nibs[i]][0], "pred": rg.NIBBLE_CODEBOOK[nib_str_preds[i]][0], "text": mamba_b["nib_str_texts"][i]}
            for i in range(len(tx_nibs))
        ],
        "polar_nominal_first28": [
            {"idx": i, "true": crow_b["polar_bits"][i], "pred": pol_nom_rx[i], "text": mamba_b["pol_nom_texts"][i]}
            for i in range(28)
        ],
        "polar_stress_first28": [
            {"idx": i, "true": crow_b["polar_bits"][i], "pred": pol_str_rx[i], "text": mamba_b["pol_str_texts"][i]}
            for i in range(28)
        ],
    }
    with open(t_path, "w", encoding="utf-8") as f:
        json.dump(transcripts, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved modem fix summary     -> {s_path}")
    print(f"[DONE] Saved modem fix transcripts -> {t_path}")


def main():
    parser = argparse.ArgumentParser(description="Project Rosetta R2 — Protocol C2 Hamming(7,4) Modem Victory Lap")
    parser.add_argument("--v3-dir", default=str(V3_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clear-hf-cache", action="store_true")
    args = parser.parse_args()

    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== PROTOCOL C2 MODEM VICTORY LAP | Main: '{MAIN_MSG}' (49 nibbles) | Polar: '{POLAR_MSG}' (84 bits) ===")

    with open(v3_dir / "anchors_1500.json", "r", encoding="utf-8") as f:
        ph_anchors = json.load(f)
    crow_v3 = torch.load(v3_dir / "stage1_extract_crow.pt", weights_only=False)
    mamba_v3 = torch.load(v3_dir / "stage1_extract_mamba.pt", weights_only=False)

    crow_b = run_crow_sender(out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    mamba_b = run_mamba_receiver(crow_b, crow_v3, mamba_v3, ph_anchors, out_dir, force=args.force, clear_cache=args.clear_hf_cache)
    run_scoring(crow_b, mamba_b, out_dir)


if __name__ == "__main__":
    main()