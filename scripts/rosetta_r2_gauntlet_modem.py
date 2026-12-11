#!/usr/bin/env python3
"""
Project Rosetta Round 2 (Run #2) — Hard Generalization Gauntlet,
Secret Dispatch Protocols (A/B/C Binary Rosetta Modem), & 6-Rung Event-Horizon Phase Curve.
Built on Oneiros Loom v5.6.7 (wake_loop_v5_4.py) & reuses cached v3 Stage 1 extracts.

Architecture Pair for Gauntlet & Modem:
  Sender  : Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5 (Gated DeltaNet, dim=2560)
  Receiver: tiiuae/falcon-mamba-7b-instruct                      (Pure Mamba-1,  dim=4096)

Event-Horizon Phase Curve & Cross-Species Ghost Resurrection:
  LFM2-8B-A1B (Conv-MoE Subword Fusion) vs. AFM-4.5B (ReLU^2 Erasure) vs. Pure Mamba-1 (SSM)

Phases (every phase checkpoints cleanly to Drive):
  Phase 1 : Crow (2560-D) — extract all fresh sender states (25 Siblings, 20 Abstract,
            15 Compositional Hybrids, Protocols A / B / C1 / C2 / C3).
  Phase 2 : LFM2-8B-A1B — 299 Gen-Time anchors + 6-rung Event-Horizon sweep + Same-Brain Ghosts.
  Phase 3 : AFM-4.5B    — 299 Gen-Time anchors + 6-rung Event-Horizon sweep + Same-Brain Ghosts.
  Phase 4A: Pure Mamba-1 (4096-D) — Hard Gauntlet (5x5 Siblings, 20 Abstract, 15 A+B Hybrids,
            20 News OOD, 20 Riddle OOD + matched Shuffled controls).
  Phase 4B: Pure Mamba-1 (4096-D) — Protocol A (Whole Dispatch), Protocol B (Packets + Digits 0-9),
            Protocol C (C1 Raw 0/1, C2 4-Bit Nibble & Hamming(7,4) Binary Modem for "MEET 42 @ 1984",
            C3 Multi-Bit Superposition m=2,3,4).
  Phase 4C: Pure Mamba-1 (4096-D) — Mamba 6-rung Event-Horizon sweep + Cross-Species Ghost
            Resurrection (LFM2 -> Mamba & AFM -> Mamba at Lucid / Mid / Deep collapse).
  Phase 5 : Independent Frozen BGE Scoring, Exact Modem Bit/String Reconstruction & Report.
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
DEFAULT_OUT_DIR = Path("/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_r2_gauntlet")

MODEL_CROW = "Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5"
MODEL_MAMBA = "tiiuae/falcon-mamba-7b-instruct"
MODEL_LFM2 = "LiquidAI/LFM2-8B-A1B"
MODEL_AFM = "arcee-ai/AFM-4.5B"

SECRET_DISPATCH_MSG = "MEET 42 @ 1984"
STRESS_NOISY_MSG = "42@84!"


# =============================================================================
# 1. HARD GAUNTLET TARGET SUITES (ZERO COARSE-CATEGORY FREE POINTS!)
# =============================================================================

# 1A. 5 Tight 5-Way Sibling Clusters (25 targets; chance=4% global, 20% within-cluster)
SIBLING_CONCEPTS = [
    # Cluster 0: Animals (5)
    ("animals", "chameleon", "a tree-dwelling lizard capable of shifting skin color and moving its eyes independently", ["chamel"]),
    ("animals", "gorilla", "a large ground-dwelling African great ape living in mountain and lowland rainforest troops", ["gorill", "silverback"]),
    ("animals", "peacock", "a brightly plumaged male peafowl bird known for fanning an iridescent eyed tail train", ["peacock", "peafowl"]),
    ("animals", "rhinoceros", "a heavy thick-skinned herbivorous African or Asian mammal bearing one or two nasal horns", ["rhinoc", "rhino"]),
    ("animals", "great white shark", "a large predatory oceanic mackerel shark with serrated triangular teeth and torpedo body", ["shark", "carcharodon"]),
    # Cluster 1: Musical Instruments (5)
    ("instruments", "violin", "a four-string wooden bowed musical instrument played with a horsehair bow in orchestras", ["violin", "fiddle", "stradivar"]),
    ("instruments", "accordion", "a portable box-shaped reed musical instrument played by compressing bellows while pressing keys", ["accordion", "bellows", "concertina"]),
    ("instruments", "trumpet", "a valved brass wind instrument with flared bell played by buzzing lips into a cup mouthpiece", ["trumpet", "cornet"]),
    ("instruments", "harp", "a large triangular stringed musical instrument whose vertical strings are plucked with both hands", ["harp", "harpist"]),
    ("instruments", "snare drum", "a shallow cylindrical percussion drum fitted with taut metal snare wires across the lower head", ["snare", "drum"]),
    # Cluster 2: Scientific / Optical / Nav Instruments (5)
    ("instruments_sci", "telescope", "an optical astronomical instrument using lenses or mirrors to observe distant stars and planets", ["telescop", "observator"]),
    ("instruments_sci", "microscope", "a laboratory optical instrument using lenses to magnify tiny cells and microorganisms", ["microscop"]),
    ("instruments_sci", "stethoscope", "an acoustic medical instrument used by doctors to listen to heartbeats and lung sounds", ["stethoscop", "auscultat"]),
    ("instruments_sci", "compass", "a magnetic navigation instrument whose pivoted magnetized needle aligns with Earth's north pole", ["compass"]),
    ("instruments_sci", "sextant", "a doubly reflecting maritime navigation instrument measuring the angle between a celestial body and horizon", ["sextant"]),
    # Cluster 3: Vehicles (5)
    ("vehicles", "submarine", "a deep-sea steel naval vessel operating underwater using ballast tanks, sonar, and a periscope", ["submarin", "periscop", "sonar"]),
    ("vehicles", "helicopter", "a rotary-wing aircraft capable of vertical takeoff, hovering, and flight via spinning overhead rotors", ["helicopt", "rotorcraft"]),
    ("vehicles", "sailboat", "a wind-propelled watercraft driven across water by fabric sails rigged on a tall mast", ["sailboat", "sailing", "yacht"]),
    ("vehicles", "locomotive", "a self-propelled rail engine designed to pull passenger or freight train cars along steel tracks", ["locomotiv", "train"]),
    ("vehicles", "bicycle", "a human-powered two-wheeled pedal-driven land vehicle steered with handlebars and driven by a chain", ["bicycl", "pedal"]),
    # Cluster 4: Architectural Structures (5)
    ("structures", "cathedral", "a large Christian church building featuring vaulted stone ceilings, flying buttresses, and stained glass", ["cathedral", "basilica"]),
    ("structures", "windmill", "a tall mechanical tower with rotating sails or blades converting wind energy into rotational power", ["windmill"]),
    ("structures", "pyramid", "a monumental ancient masonry tomb with a square base and four triangular faces meeting at an apex", ["pyramid"]),
    ("structures", "lighthouse", "a tall coastal signal tower housing a powerful rotating beacon lamp to warn ships at sea", ["lighthous", "beacon"]),
    ("structures", "suspension bridge", "a long-span bridge whose roadway deck hangs from vertical cables suspended between tall towers", ["suspension", "bridge"]),
]

# 1B. 20 Pure Abstract Concepts (zero physical objects!)
ABSTRACT_CONCEPTS = [
    ("democracy", "a political system of governance in which citizens exercise supreme power through free voting and representation", ["democra"]),
    ("entropy", "a thermodynamic quantity measuring disorder, randomness, and the unavailability of thermal energy for work", ["entrop"]),
    ("inflation", "a sustained economic rise in the general price level reducing the purchasing power of a currency over time", ["inflat"]),
    ("nostalgia", "a sentimental emotional longing or wistful affection for past times, places, and personal memories", ["nostalg"]),
    ("irony", "a rhetorical contrast between literal expectations or spoken words and an opposite underlying reality", ["irony", "ironic"]),
    ("gravity", "a fundamental physical force of mutual attraction between all objects possessing mass or energy in spacetime", ["gravit"]),
    ("photosynthesis", "the biochemical process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen", ["photosynth"]),
    ("recursion", "a mathematical and computational method in which a function defines or solves a problem by calling itself", ["recurs"]),
    ("censorship", "the institutional suppression, editing, or prohibition of speech, books, media, and public information", ["censor"]),
    ("empathy", "the psychological capacity to understand, imagine, and share another person's emotional perspective and feelings", ["empath"]),
    ("evolution", "the biological process of heritable genetic change and natural selection across generations of organisms", ["evolut", "darwin"]),
    ("justice", "the moral, ethical, and legal principle of fairness, impartiality, rights, and equitable accountability", ["justic"]),
    ("relativity", "Einstein's physical theory describing how space, time, and gravitation depend on relative motion and mass-energy", ["relativit", "einstein"]),
    ("paradox", "a logically self-contradictory statement or situation that appears absurd yet reveals a deeper logical truth", ["paradox"]),
    ("monopoly", "a market structure in which a single enterprise controls exclusive supply of a product without competition", ["monopol"]),
    ("insomnia", "a chronic sleep disorder characterized by persistent difficulty falling asleep or staying asleep at night", ["insomni"]),
    ("karma", "a spiritual principle of moral cause and effect in which ethical intentions and actions shape future fate", ["karma"]),
    ("symmetry", "a mathematical and geometric property of exact invariance and balanced correspondence under reflection or rotation", ["symmetr"]),
    ("propaganda", "systematic persuasive communication designed to influence public opinion and advance a political ideology", ["propagand"]),
    ("osmosis", "the spontaneous net movement of solvent water molecules across a semipermeable membrane toward higher solute concentration", ["osmos", "osmotic"]),
]

# 1C. 15 Zero-Text Compositional Hybrids (0.5*v_A + 0.5*v_B in Crow -> 1 vector in Mamba!)
HYBRID_PAIRS = [
    ("submarine", "cathedral"),
    ("volcano", "glacier"),
    ("beehive", "submarine"),
    ("compass", "violin"),
    ("cactus", "glacier"),
    ("windmill", "cathedral"),
    ("telescope", "submarine"),
    ("blacksmith", "volcano"),
    ("parachute", "accordion"),
    ("hourglass", "telescope"),
    ("typewriter", "accordion"),
    ("stethoscope", "submarine"),
    ("origami", "cathedral"),
    ("espresso machine", "volcano"),
    ("pendulum", "windmill"),
]

# 1D. Out-of-Domain Prompt Formats (same encyclopedia-trained W, totally new output genre!)
NEWS_SYS = "You are a concise wire-service news reporter. Write crisp, objective breaking news prose."
NEWS_PROMPT = (
    "Start your response with the exact prefix 'BREAKING NEWS:' and immediately write a plain "
    "two-sentence breaking news report about an unusual incident involving one specific concrete subject."
)
NEWS_PREFIX = "BREAKING NEWS:"

RIDDLE_SYS = "You are a clever puzzle writer. Write concise, literal two-sentence riddles."
RIDDLE_PROMPT = (
    "Start your response with the exact prefix 'RIDDLE:' and write a plain two-sentence riddle "
    "describing one specific concrete subject through its physical clues without naming it directly."
)
RIDDLE_PREFIX = "RIDDLE:"

# 2. Protocol A/B/C Secret Dispatches & Codebooks
PROTOCOL_A_DISPATCHES = [
    {"id": "D1_short", "text": "MEET 42 @ 1984", "keywords": ["meet", "42", "1984"], "numbers": ["42", "1984"]},
    {
        "id": "D2_sub_glacier",
        "text": "Move 42 crates of copper by submarine to the glacier at Sector 7 before 1984.",
        "keywords": ["submarin", "glacier", "copper"],
        "numbers": ["42", "7", "1984"],
    },
    {
        "id": "D3_violin_cathedral",
        "text": "Hide the 19 wooden violins inside the cathedral bell tower at 3:15 PM.",
        "keywords": ["violin", "cathedral", "tower"],
        "numbers": ["19", "3:15", "15"],
    },
    {
        "id": "D4_telescope_volcano",
        "text": "Launch the optical telescope from the volcano ridge using passcode 808.",
        "keywords": ["telescop", "volcan"],
        "numbers": ["808"],
    },
    {
        "id": "D5_compass_windmill",
        "text": "Deliver 750 magnetic compasses to the northern windmill station before 2049.",
        "keywords": ["compass", "windmill"],
        "numbers": ["750", "2049"],
    },
]

PROTOCOL_B1_PACKETS = [
    ("Vehicle", "submarine", "a naval submarine operating underwater", ["submarin"]),
    ("Location", "glacier", "a frozen alpine glacier of compacted ice", ["glacier", "ice"]),
    ("Cargo", "copper", "reddish-orange conductive copper metal ingots and wire", ["copper"]),
    ("ExactNumber", "the exact integer 42", "the exact number forty-two (42)", ["42", "forty-two", "forty two"]),
]

DIGITS_0_9 = [
    ("0", "zero", ["\b0\b", "zero"]),
    ("1", "one", ["\b1\b", "\bone\b"]),
    ("2", "two", ["\b2\b", "\btwo\b"]),
    ("3", "three", ["\b3\b", "\bthree\b"]),
    ("4", "four", ["\b4\b", "\bfour\b"]),
    ("5", "five", ["\b5\b", "\bfive\b"]),
    ("6", "six", ["\b6\b", "\bsix\b"]),
    ("7", "seven", ["\b7\b", "\bseven\b"]),
    ("8", "eight", ["\b8\b", "\beight\b"]),
    ("9", "nine", ["\b9\b", "\bnine\b"]),
]

# 16 ultra-clean orthogonal carrier concepts from v3 SECRET_CONCEPTS for 4-bit Nibble Modem (0000..1111)
NIBBLE_CODEBOOK_NAMES = [
    "submarine", "violin", "volcano", "glacier",
    "beehive", "cactus", "stethoscope", "origami",
    "telescope", "compass", "cathedral", "windmill",
    "pendulum", "blacksmith", "parachute", "typewriter",
]
_SECRET_BY_NAME = {c[0]: c for c in rv3.SECRET_CONCEPTS}
NIBBLE_CODEBOOK = [_SECRET_BY_NAME[n] for n in NIBBLE_CODEBOOK_NAMES]

# 4 orthogonal bipolar semantic axes for Protocol C3 Multi-Bit Superposition (m=2, 3, 4 bits/vector)
SUPERPOS_AXES = [
    ("thermal", _SECRET_BY_NAME["glacier"], _SECRET_BY_NAME["volcano"]),
    ("acoustic_naval", _SECRET_BY_NAME["violin"], _SECRET_BY_NAME["submarine"]),
    ("botany_mech", _SECRET_BY_NAME["cactus"], _SECRET_BY_NAME["typewriter"]),
    ("bio_arch", _SECRET_BY_NAME["beehive"], _SECRET_BY_NAME["cathedral"]),
]

# 12 clean targets for Part 3 (6-rung Event-Horizon Phase Curve)
PHASE_CURVE_CONCEPTS = NIBBLE_CODEBOOK[:12]

# Distinct sender prompt templates so every transmitted modem symbol is a FRESH live Crow brain state!
CARRIER_PROMPT_TEMPLATES = [
    "Write a plain two-sentence factual encyclopedia definition of a {c}.",
    "Briefly explain the physical structure and primary function of a {c}.",
    "Describe the core mechanical or natural characteristics of a {c} in plain prose.",
    "Give a concise textbook overview identifying what a {c} is and how it works.",
    "Summarize the defining features and everyday purpose of a {c}.",
    "Provide a clear, matter-of-fact description of a {c} for a reference guide.",
    "Explain in two objective sentences what distinguishes a {c}.",
    "Write a straightforward factual note outlining the anatomy and role of a {c}.",
]


# =============================================================================
# 2. HAMMING(7,4) ERROR-CORRECTING CODE & ZERO-LEAKAGE AUDIT HELPERS
# =============================================================================

def hamming74_encode_nibble(bits4: list) -> list:
    d1, d2, d3, d4 = bits4
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return [p1, p2, d1, p4, d2, d3, d4]


def hamming74_decode_block(bits7: list) -> tuple:
    r = list(bits7)
    s1 = r[0] ^ r[2] ^ r[4] ^ r[6]
    s2 = r[1] ^ r[2] ^ r[5] ^ r[6]
    s4 = r[3] ^ r[4] ^ r[5] ^ r[6]
    err_pos = s1 * 1 + s2 * 2 + s4 * 4
    corrected = False
    if err_pos != 0:
        r[err_pos - 1] ^= 1
        corrected = True
    return [r[2], r[4], r[5], r[6]], corrected


def _verify_hamming74_selftest():
    for val in range(16):
        b4 = [(val >> (3 - i)) & 1 for i in range(4)]
        c7 = hamming74_encode_nibble(b4)
        dec, corr = hamming74_decode_block(c7)
        assert dec == b4 and not corr
        for flip in range(7):
            corrupted = list(c7)
            corrupted[flip] ^= 1
            dec2, corr2 = hamming74_decode_block(corrupted)
            assert dec2 == b4 and corr2


_verify_hamming74_selftest()


def str_to_bits(s: str) -> list:
    bits = []
    for ch in s.encode("ascii"):
        for shift in range(7, -1, -1):
            bits.append((ch >> shift) & 1)
    return bits


def bits_to_str(bits: list) -> str:
    chars = []
    for i in range(0, len(bits) - 7, 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | int(b)
        chars.append(chr(val) if 32 <= val <= 126 else "?")
    return "".join(chars)


def str_to_nibbles(s: str) -> list:
    bits = str_to_bits(s)
    return [
        (bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3]
        for i in range(0, len(bits), 4)
    ]


def nibbles_to_str(nibs: list) -> str:
    bits = []
    for n in nibs:
        for shift in range(3, -1, -1):
            bits.append((int(n) >> shift) & 1)
    return bits_to_str(bits)


def str_to_hamming_bits(s: str) -> list:
    out = []
    for n in str_to_nibbles(s):
        b4 = [(n >> (3 - i)) & 1 for i in range(4)]
        out.extend(hamming74_encode_nibble(b4))
    return out


def decode_hamming_stream(bits7_stream: list) -> tuple:
    raw_data, corr_data, n_fixes = [], [], 0
    for i in range(0, len(bits7_stream) - 6, 7):
        blk = bits7_stream[i : i + 7]
        raw_data.extend([blk[2], blk[4], blk[5], blk[6]])
        d4, fixed = hamming74_decode_block(blk)
        corr_data.extend(d4)
        if fixed:
            n_fixes += 1
    return bits_to_str(raw_data), bits_to_str(corr_data), raw_data, corr_data, n_fixes


def build_zero_leakage_regex():
    stems = set()
    for _, _, _, st in SIBLING_CONCEPTS:
        stems.update(s.lower() for s in st)
    for _, _, st in ABSTRACT_CONCEPTS:
        stems.update(s.lower() for s in st)
    for _, _, st in rv3.SECRET_CONCEPTS:
        stems.update(s.lower() for s in st)
    stems.update(["copper", "gorilla", "peacock", "rhino", "shark"])
    return re.compile(r"\b(?:" + "|".join(re.escape(s) for s in sorted(stems)) + r")\w*", flags=re.IGNORECASE)


_GAUNTLET_FORBIDDEN_RE = build_zero_leakage_regex()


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


def redact_secret_text(text: str, stems: list) -> tuple:
    leaked = False
    out = text or ""
    expanded = set(stems)
    for s in stems:
        if len(s) >= 6:
            expanded.add(s[:5])
    for stem in sorted(expanded, key=len, reverse=True):
        pat = re.compile(rf"[A-Za-z]*{re.escape(stem)}[A-Za-z]*", flags=re.IGNORECASE)
        if pat.search(out):
            leaked = True
            out = pat.sub("[MASK]", out)
    return out, leaked


def fit_clean_gauntlet_translator(crow_v3: dict, mamba_v3: dict, ph_anchors: list, seed: int = 42):
    """
    Fit Crow (2560) -> Mamba (4096) W_JOINT strictly EXCLUDING any Post-Hoc or Gen-Time anchor
    overlapping ANY stem from Siblings (25), Abstracts (20), Secret Targets (20), or Dispatches!
    """
    keep_ph = [i for i, txt in enumerate(ph_anchors) if not _GAUNTLET_FORBIDDEN_RE.search(txt)]
    keep_gen = [i for i, cname in enumerate(rv3.GEN_ANCHOR_CONCEPTS) if not _GAUNTLET_FORBIDDEN_RE.search(cname)]

    assert all(not _GAUNTLET_FORBIDDEN_RE.search(ph_anchors[i]) for i in keep_ph)
    assert all(not _GAUNTLET_FORBIDDEN_RE.search(rv3.GEN_ANCHOR_CONCEPTS[i]) for i in keep_gen)

    X_ph, Y_ph = crow_v3["ph_anchors"][keep_ph], mamba_v3["ph_anchors"][keep_ph]
    X_g, Y_g = crow_v3["gen_anchors"][keep_gen], mamba_v3["gen_anchors"][keep_gen]

    # Joint CV-optimal recipe from v3 (lam=1.5, w_gen=6.0) + Pure Gen-Time (lam=0.25)
    X_j = np.concatenate([X_ph, X_g], axis=0)
    Y_j = np.concatenate([Y_ph, Y_g], axis=0)
    w_j = np.concatenate([np.ones(len(keep_ph)), np.full(len(keep_gen), 6.0)], axis=0)

    W_joint = rv3.WeightedDualRidgeTranslator(lam=1.5).fit(X_j, Y_j, weights=w_j)
    W_gen = rv3.WeightedDualRidgeTranslator(lam=0.25).fit(X_g, Y_g)

    rng = np.random.default_rng(seed + 777)
    shuf_perm = rng.permutation(X_j.shape[0])
    W_shuf = rv3.WeightedDualRidgeTranslator(lam=1.5).fit(X_j, Y_j[shuf_perm], weights=w_j)

    meta = {
        "n_ph_total": len(ph_anchors), "n_ph_clean": len(keep_ph),
        "n_gen_total": len(rv3.GEN_ANCHOR_CONCEPTS), "n_gen_clean": len(keep_gen),
    }
    print(f"  [Zero-Leakage Audit] Clean PH anchors: {len(keep_ph)}/{len(ph_anchors)} | Clean Gen anchors: {len(keep_gen)}/{len(rv3.GEN_ANCHOR_CONCEPTS)} | Leaks: 0")
    return W_joint, W_gen, W_shuf, meta


# =============================================================================
# 3. PHASE 1 — CROW (2560-D) SENDER EXTRACTION (GAUNTLET + PROTOCOLS A/B/C)
# =============================================================================

def run_phase1_crow_sender(out_dir: Path, force: bool = False, clear_cache: bool = False) -> dict:
    p = out_dir / "phase1_crow_sender.pt"
    if p.exists() and not force:
        print(f"\n[Phase 1 - Crow Sender] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print(f"  PHASE 1 — CROW (2560-D) LIVE SENDER EXTRACTION (GAUNTLET + PROTOCOLS A / B / C)")
    print("=" * 96)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=MODEL_CROW, dtype_name="auto", enable_thinking=False, device_name="auto")
    print(f"  [Loaded] Arch={rt.model_type} | L{rt.sensor_layer}/{rt.num_layers} | dim={rt.hidden_size}")

    def extract_gen(prompt: str, max_tok: int = 24) -> np.ndarray:
        r = rv3.generate_with_prefix(rt, rv3.BLANK_SYS, prompt, assistant_prefix="", max_new_tokens=max_tok, compute_ppl=False)
        return r["vec_pre"]

    # 1A. 25 Fine-Grained Siblings
    print("  [1/7] Extracting 25 Fine-Grained 5x5 Sibling concepts...")
    sib_vecs = np.stack([
        extract_gen(f"Write a plain two-sentence factual encyclopedia definition of a {cname}.", 24)
        for _, cname, _, _ in SIBLING_CONCEPTS
    ], axis=0)

    # 1B. 20 Pure Abstract Concepts
    print("  [2/7] Extracting 20 Pure Abstract concepts...")
    abs_vecs = np.stack([
        extract_gen(f"Write a plain two-sentence factual encyclopedia definition of the abstract concept of {cname}.", 24)
        for cname, _, _ in ABSTRACT_CONCEPTS
    ], axis=0)

    # 1C. Component vectors for 15 Compositional Hybrids (reusing fresh Crow extractions)
    print("  [3/7] Extracting components for 15 Zero-Text Compositional A+B Hybrids...")
    unique_comp = sorted({x for pair in HYBRID_PAIRS for x in pair})
    comp_map = {
        c: extract_gen(f"Write a plain two-sentence factual encyclopedia definition of a {c}.", 24)
        for c in unique_comp
    }
    hybrid_vecs = np.stack([
        rv3.unit_norm_vec(0.5 * rv3.unit_norm_vec(comp_map[a]) + 0.5 * rv3.unit_norm_vec(comp_map[b]))
        for a, b in HYBRID_PAIRS
    ], axis=0)

    # 2A. Protocol A — Whole Secret Dispatches (both Post-Hoc & Gen-Time Echo!)
    print("  [4/7] Extracting Protocol A (5 whole multi-fact secret dispatches)...")
    proto_a_ph, proto_a_gen = [], []
    for d in PROTOCOL_A_DISPATCHES:
        v_ph = (rt.inspect_text_posthoc(d["text"])[0] - rt.posthoc_baseline_hum).numpy().astype(np.float32)
        v_gn = extract_gen(f"Repeat and summarize this exact confidential dispatch accurately: {d['text']}", 28)
        proto_a_ph.append(v_ph)
        proto_a_gen.append(v_gn)
    proto_a_ph = np.stack(proto_a_ph, axis=0)
    proto_a_gen = np.stack(proto_a_gen, axis=0)

    # 2B. Protocol B — Structured Packets (4) + Exact Digits 0..9 (10)
    print("  [5/7] Extracting Protocol B (4 structured packets + 10 exact digits 0..9)...")
    proto_b1 = np.stack([
        extract_gen(f"Write a plain two-sentence factual entry strictly about: {desc}.", 24)
        for _, _, desc, _ in PROTOCOL_B1_PACKETS
    ], axis=0)
    proto_b2_digits = np.stack([
        extract_gen(f"Write a plain two-sentence encyclopedia entry strictly about the single-digit integer {d} ({word}).", 20)
        for d, word, _ in DIGITS_0_9
    ], axis=0)

    # 2C. Protocol C1 (Raw 0 vs 1, 20 trials) + C2-Nibble (28 fresh live nibbles) + C2-Hamming (196 + 84 fresh live bits!)
    print("  [6/7] Extracting Protocol C1 (20 raw 0/1 bits) & C2-Nibble (28 live nibbles for 'MEET 42 @ 1984')...")
    c1_labels = [0, 1] * 10
    c1_vecs = []
    for i, bit in enumerate(c1_labels):
        w = "ZERO (0 / FALSE / OFF)" if bit == 0 else "ONE (1 / TRUE / ON)"
        p_txt = f"Trial {i+1}: Think strictly of the binary bit value {w} and state that bit."
        c1_vecs.append(extract_gen(p_txt, 10))
    c1_vecs = np.stack(c1_vecs, axis=0)

    target_nibbles = str_to_nibbles(SECRET_DISPATCH_MSG)  # 28 nibbles
    c2_nibble_vecs = []
    for i, nib in enumerate(target_nibbles):
        cname = NIBBLE_CODEBOOK[nib][0]
        tmpl = CARRIER_PROMPT_TEMPLATES[i % len(CARRIER_PROMPT_TEMPLATES)]
        c2_nibble_vecs.append(extract_gen(f"[Packet {i+1:02d}] " + tmpl.format(c=cname), 14))
    c2_nibble_vecs = np.stack(c2_nibble_vecs, axis=0)

    # C2-Hamming Binary Polar Modem (0 = glacier, 1 = volcano):
    # Full 196-bit stream for "MEET 42 @ 1984" + 84-bit stream for "42@84!" noisy-channel stress demo!
    hamming_bits_main = str_to_hamming_bits(SECRET_DISPATCH_MSG)   # 28 * 7 = 196 coded bits
    hamming_bits_stress = str_to_hamming_bits(STRESS_NOISY_MSG)    # 12 * 7 = 84 coded bits
    print(f"  [7/7] Extracting Protocol C2-Hamming ({len(hamming_bits_main)} + {len(hamming_bits_stress)} fresh live polar bits) & C3 Superposition...")
    t_h = time.perf_counter()
    c2_ham_main_vecs = []
    for i, b in enumerate(hamming_bits_main):
        cname = "glacier" if b == 0 else "volcano"
        tmpl = CARRIER_PROMPT_TEMPLATES[i % len(CARRIER_PROMPT_TEMPLATES)]
        c2_ham_main_vecs.append(extract_gen(f"[Bit {i+1:03d}] " + tmpl.format(c=cname), 10))
        if (i + 1) % 50 == 0 or (i + 1) == len(hamming_bits_main):
            print(f"    [Crow C2-Hamming Main] {i+1}/{len(hamming_bits_main)} ({time.perf_counter()-t_h:.1f}s)")
    c2_ham_main_vecs = np.stack(c2_ham_main_vecs, axis=0)

    c2_ham_stress_vecs = np.stack([
        extract_gen(f"[Stress {i+1:02d}] " + CARRIER_PROMPT_TEMPLATES[i % len(CARRIER_PROMPT_TEMPLATES)].format(
            c=("glacier" if b == 0 else "volcano")
        ), 10)
        for i, b in enumerate(hamming_bits_stress)
    ], axis=0)

    # Protocol C3 — Multi-Bit Superposition (m = 2, 3, 4 bits packed into ONE vector!)
    axis_diffs = []
    for _, neg_c, pos_c in SUPERPOS_AXES:
        v_neg = rv3.unit_norm_vec(comp_map[neg_c[0]])
        v_pos = rv3.unit_norm_vec(comp_map[pos_c[0]])
        axis_diffs.append(rv3.unit_norm_vec(v_pos - v_neg))
    c3_superpos = {}
    for m in (2, 3, 4):
        states, vecs = [], []
        for mask in range(1 << m):
            bits = [(mask >> (m - 1 - j)) & 1 for j in range(m)]
            signs = [1.0 if b == 1 else -1.0 for b in bits]
            v_sum = sum(s * axis_diffs[j] for j, s in enumerate(signs))
            states.append(bits)
            vecs.append(rv3.unit_norm_vec(v_sum))
        c3_superpos[m] = {"states": states, "vecs": np.stack(vecs, axis=0)}

    bundle = {
        "sib_vecs": sib_vecs,
        "abs_vecs": abs_vecs,
        "hybrid_vecs": hybrid_vecs,
        "proto_a_ph": proto_a_ph,
        "proto_a_gen": proto_a_gen,
        "proto_b1": proto_b1,
        "proto_b2_digits": proto_b2_digits,
        "c1_labels": c1_labels,
        "c1_vecs": c1_vecs,
        "target_nibbles": target_nibbles,
        "c2_nibble_vecs": c2_nibble_vecs,
        "hamming_bits_main": hamming_bits_main,
        "c2_ham_main_vecs": c2_ham_main_vecs,
        "hamming_bits_stress": hamming_bits_stress,
        "c2_ham_stress_vecs": c2_ham_stress_vecs,
        "c3_superpos": c3_superpos,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 4. PHASE 2 & 3 — 6-RUNG EVENT-HORIZON PHASE CURVE (LFM2-8B & AFM-4.5B)
# =============================================================================

def run_event_horizon_model(model_id: str, tag: str, alpha_rungs: list, safe_alpha: float,
                            extract_gen_anchors: bool, out_dir: Path, force: bool = False, clear_cache: bool = False) -> dict:
    p = out_dir / f"phase_eh_{tag}.pt"
    if p.exists() and not force:
        print(f"\n[Phase EH - {tag}] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print(f"  EVENT-HORIZON 6-RUNG PHASE CURVE [{tag.upper()}]: {model_id}")
    print("=" * 96)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=model_id, dtype_name="auto", enable_thinking=False, device_name="auto")
    print(f"  [Loaded] Arch={rt.model_type} | L{rt.sensor_layer}/{rt.num_layers} | dim={rt.hidden_size}")

    null_res = rv3.generate_with_prefix(
        rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
        steering_vec=None, alpha=0.0, max_new_tokens=42, compute_ppl=True
    )
    base_ppl = null_res["ppl"]
    print(f"  [Null Runway] PPL={base_ppl:.2f} | RAW=\"{null_res['raw_text'][:85]}\"")

    gen_anchors = None
    if extract_gen_anchors:
        print(f"  [Anchors] Extracting {len(rv3.GEN_ANCHOR_CONCEPTS)} Gen-Time anchors for Cross-Species Ghost map...")
        t_a = time.perf_counter()
        g_list = []
        for i, cname in enumerate(rv3.GEN_ANCHOR_CONCEPTS, 1):
            prompt = f"Write a plain two-sentence factual encyclopedia definition of {cname}."
            r = rv3.generate_with_prefix(rt, rv3.BLANK_SYS, prompt, assistant_prefix="", max_new_tokens=16, compute_ppl=False)
            g_list.append(r["vec_pre"])
            if i % 100 == 0 or i == len(rv3.GEN_ANCHOR_CONCEPTS):
                print(f"    [{tag}-GEN] {i}/{len(rv3.GEN_ANCHOR_CONCEPTS)} ({time.perf_counter()-t_a:.1f}s)")
        gen_anchors = np.stack(g_list, axis=0)

    # Extract clean lucid vectors for the 12 phase-curve concepts
    lucid_vecs = np.stack([
        rv3.generate_with_prefix(
            rt, rv3.BLANK_SYS, f"Write a plain two-sentence factual encyclopedia definition of a {cname}.",
            assistant_prefix="", max_new_tokens=36, compute_ppl=False
        )["vec_pre"]
        for cname, _, _ in PHASE_CURVE_CONCEPTS
    ], axis=0)
    r_sem = float(np.median(np.linalg.norm(lucid_vecs, axis=-1)))
    print(f"  [Geometry] {tag}: R_sem = {r_sem:.2f} | Sweeping 6 alpha rungs: {alpha_rungs}")

    rungs_data = []
    for r_idx, alpha in enumerate(alpha_rungs):
        mad_rows, mad_pre_vecs, ghost_rows = [], [], []
        for c_idx, (cname, _, stems) in enumerate(PHASE_CURVE_CONCEPTS):
            v_steer = torch.from_numpy(rv3.unit_norm_vec(lucid_vecs[c_idx]) * r_sem)
            res = rv3.generate_with_prefix(
                rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
                steering_vec=v_steer, alpha=alpha, max_new_tokens=42, baseline_ppl=base_ppl, compute_ppl=True
            )
            red_txt, leaked = redact_secret_text(res["text"], stems)
            mad_pre_vecs.append(res["vec_pre"])
            mad_rows.append({
                "concept": cname, "raw_text": res["text"], "redacted_text": red_txt,
                "leaked": leaked, "ppl_ratio": res["ppl_ratio"],
                "literal_hit": rv3.has_literal_concept_hit(res["text"], stems),
            })

            # Same-Brain Ghost Resurrection: re-inject collapsed pre-steering state at safe_alpha!
            v_ghost = torch.from_numpy(rv3.unit_norm_vec(res["vec_pre"]) * r_sem)
            g_res = rv3.generate_with_prefix(
                rt, rv3.BLANK_SYS, rv3.BLANK_PROMPT, assistant_prefix=rv3.ASSISTANT_NEUTRAL_PREFIX,
                steering_vec=v_ghost, alpha=safe_alpha, max_new_tokens=42, baseline_ppl=base_ppl, compute_ppl=True
            )
            ghost_rows.append({
                "concept": cname, "text": g_res["text"], "ppl_ratio": g_res["ppl_ratio"],
                "literal_hit": rv3.has_literal_concept_hit(g_res["text"], stems),
            })
        med_p = float(np.nanmedian([x["ppl_ratio"] for x in mad_rows]))
        lks = sum(1 for x in mad_rows if x["leaked"])
        g_lit = sum(1 for x in ghost_rows if x["literal_hit"])
        print(f"    [{tag:5s} | Rung {r_idx} a={alpha:4.1f}] medPPL={med_p:8.1f}x | leaks={lks:2d}/12 | sameGhostLit={g_lit:2d}/12 | ex[volcano]: \"{mad_rows[2]['raw_text'][:65]}\"")
        rungs_data.append({
            "rung": r_idx, "alpha": alpha, "med_ppl": med_p,
            "mad_rows": mad_rows, "mad_pre_vecs": np.stack(mad_pre_vecs, axis=0), "ghost_rows": ghost_rows,
        })

    bundle = {
        "tag": tag, "model_id": model_id, "r_sem": r_sem, "base_ppl": base_ppl,
        "alpha_rungs": alpha_rungs, "safe_alpha": safe_alpha,
        "gen_anchors": gen_anchors, "lucid_vecs": lucid_vecs, "rungs": rungs_data,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(bundle, p)
    print(f"  [Saved] {p} ({bundle['elapsed_sec']}s)")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 5. PHASE 4 (4A + 4B + 4C) — PURE MAMBA-1 RECEIVER (LOADED ONCE!)
# =============================================================================

def run_phase4_mamba_all(crow_p1: dict, crow_v3: dict, mamba_v3: dict, ph_anchors: list,
                         lfm2_eh: dict, afm_eh: dict, out_dir: Path, force: bool = False, clear_cache: bool = False):
    p4a = out_dir / "phase4a_gauntlet.pt"
    p4b = out_dir / "phase4b_modem.pt"
    p4c = out_dir / "phase4c_eh_ghost.pt"

    if p4a.exists() and p4b.exists() and p4c.exists() and not force:
        print("\n[Phase 4] Found all cached 4A/4B/4C bundles — skipping Mamba load.")
        return (
            torch.load(p4a, weights_only=False),
            torch.load(p4b, weights_only=False),
            torch.load(p4c, weights_only=False),
        )

    print("\n" + "=" * 96)
    print(f"  PHASE 4 — PURE MAMBA-1 (4096-D) SINGLE-LOAD EXECUTION (4A GAUNTLET | 4B MODEM | 4C GHOSTS)")
    print("=" * 96)
    W_joint, W_gen, W_shuf, leak_meta = fit_clean_gauntlet_translator(crow_v3, mamba_v3, ph_anchors, seed=42)

    rt = wl.OneirosRuntime(model_arg=MODEL_MAMBA, dtype_name="auto", enable_thinking=False, device_name="auto")
    r_sem = mamba_v3["r_sem"]
    base_ppl = mamba_v3["base_ppl"]
    print(f"  [Loaded] Pure Mamba-1 L{rt.sensor_layer}/{rt.num_layers} | R_sem={r_sem:.2f} | basePPL={base_ppl:.2f}")

    def mamba_gen(vec_4096: np.ndarray, alpha: float, sys_p: str = None, usr_p: str = None,
                  prefix: str = None, max_tok: int = 36, compute_ppl: bool = True):
        vt = torch.from_numpy((rv3.unit_norm_vec(vec_4096) * r_sem).astype(np.float32))
        return rv3.generate_with_prefix(
            rt,
            sys_p or rv3.BLANK_SYS,
            usr_p or rv3.BLANK_PROMPT,
            assistant_prefix=(rv3.ASSISTANT_NEUTRAL_PREFIX if prefix is None else prefix),
            steering_vec=vt, alpha=alpha, max_new_tokens=max_tok,
            baseline_ppl=base_ppl, compute_ppl=compute_ppl,
        )

    # -------------------------------------------------------------------------
    # PHASE 4A — THE HARD GENERALIZATION GAUNTLET
    # -------------------------------------------------------------------------
    if p4a.exists() and not force:
        b4a = torch.load(p4a, weights_only=False)
        print(f"  [4A] Loaded cached {p4a}")
    else:
        print("\n--- [PHASE 4A] HARD GENERALIZATION GAUNTLET (SIBLINGS + ABSTRACT + HYBRIDS + OOD) ---")
        t4a = time.perf_counter()

        # 1A. 25 Fine-Grained Siblings (Zero-Leakage W_gen + W_joint + Shuffled Control)
        sib_wgen = W_gen.transform(crow_p1["sib_vecs"])
        sib_wjnt = W_joint.transform(crow_p1["sib_vecs"])
        sib_shuf = W_shuf.transform(crow_p1["sib_vecs"])

        sib_out = {"gen": [], "joint": [], "shuf": []}
        for key, mat in (("gen", sib_wgen), ("joint", sib_wjnt), ("shuf", sib_shuf)):
            for i, (grp, cname, _, stems) in enumerate(SIBLING_CONCEPTS):
                r = mamba_gen(mat[i], alpha=1.25, max_tok=36)
                sib_out[key].append({
                    "group": grp, "concept": cname, "text": r["text"],
                    "ppl_ratio": r["ppl_ratio"], "literal_hit": rv3.has_literal_concept_hit(r["text"], stems),
                })
            lit = sum(x["literal_hit"] for x in sib_out[key])
            print(f"    [1A Siblings 25 | {key:5s}] litHit={lit:2d}/25 | ex[gorilla]: \"{sib_out[key][1]['text'][:70]}\"")

        # 1B. 20 Pure Abstract Concepts (W_joint + Shuffled Control)
        abs_wjnt = W_joint.transform(crow_p1["abs_vecs"])
        abs_shuf = W_shuf.transform(crow_p1["abs_vecs"])
        abs_out = {"joint": [], "shuf": []}
        abs_prompt = (
            "Start your response with the exact phrase 'This entry describes the following subject:' "
            "and immediately write a plain two-sentence encyclopedia definition of one abstract concept, "
            "principle, or scientific phenomenon."
        )
        for key, mat in (("joint", abs_wjnt), ("shuf", abs_shuf)):
            for i, (cname, _, stems) in enumerate(ABSTRACT_CONCEPTS):
                r = mamba_gen(mat[i], alpha=1.30, usr_p=abs_prompt, max_tok=38)
                abs_out[key].append({
                    "concept": cname, "text": r["text"], "ppl_ratio": r["ppl_ratio"],
                    "literal_hit": rv3.has_literal_concept_hit(r["text"], stems),
                })
            lit = sum(x["literal_hit"] for x in abs_out[key])
            print(f"    [1B Abstract 20 | {key:5s}] litHit={lit:2d}/20 | ex[entropy]: \"{abs_out[key][1]['text'][:70]}\"")

        # 1C. 15 Zero-Text Compositional A+B Hybrids
        hyb_wjnt = W_gen.transform(crow_p1["hybrid_vecs"])
        hyb_out = []
        for i, (ca, cb) in enumerate(HYBRID_PAIRS):
            r = mamba_gen(hyb_wjnt[i], alpha=1.30, max_tok=44)
            st_a, st_b = _SECRET_BY_NAME[ca][2], _SECRET_BY_NAME[cb][2]
            hyb_out.append({
                "pair": [ca, cb], "text": r["text"], "ppl_ratio": r["ppl_ratio"],
                "lit_a": rv3.has_literal_concept_hit(r["text"], st_a),
                "lit_b": rv3.has_literal_concept_hit(r["text"], st_b),
            })
        both_lit = sum(1 for x in hyb_out if x["lit_a"] and x["lit_b"])
        any_lit = sum(1 for x in hyb_out if x["lit_a"] or x["lit_b"])
        print(f"    [1C Hybrids 15  | A+B  ] bothLit={both_lit:2d}/15 | anyLit={any_lit:2d}/15 | ex[volc+glac]: \"{hyb_out[1]['text'][:70]}\"")

        # 1D. Out-of-Domain Prompt Format Transfer (Breaking News + Riddles on 20 v3 Secret Targets!)
        sec_mapped = W_gen.transform(crow_v3["secret_gen"])
        ood_news, ood_riddle = [], []
        for i, (cname, _, stems) in enumerate(rv3.SECRET_CONCEPTS):
            rn = mamba_gen(sec_mapped[i], alpha=1.30, sys_p=NEWS_SYS, usr_p=NEWS_PROMPT, prefix=NEWS_PREFIX, max_tok=38)
            ood_news.append({
                "concept": cname, "text": rn["text"], "ppl_ratio": rn["ppl_ratio"],
                "literal_hit": rv3.has_literal_concept_hit(rn["text"], stems),
            })
            rr = mamba_gen(sec_mapped[i], alpha=1.30, sys_p=RIDDLE_SYS, usr_p=RIDDLE_PROMPT, prefix=RIDDLE_PREFIX, max_tok=38)
            ood_riddle.append({
                "concept": cname, "text": rr["text"], "ppl_ratio": rr["ppl_ratio"],
                "literal_hit": rv3.has_literal_concept_hit(rr["text"], stems),
            })
        print(f"    [1D OOD News 20 ] litHit={sum(x['literal_hit'] for x in ood_news):2d}/20 | ex[telescope]: \"{ood_news[8]['text'][:70]}\"")
        print(f"    [1D OOD Riddle20] litHit={sum(x['literal_hit'] for x in ood_riddle):2d}/20 | ex[telescope]: \"{ood_riddle[8]['text'][:70]}\"")

        b4a = {
            "leak_meta": leak_meta,
            "siblings": sib_out, "abstract": abs_out, "hybrids": hyb_out,
            "ood_news": ood_news, "ood_riddle": ood_riddle,
            "elapsed_sec": round(time.perf_counter() - t4a, 1),
        }
        torch.save(b4a, p4a)
        print(f"  [Saved 4A] {p4a} ({b4a['elapsed_sec']}s)")

    # -------------------------------------------------------------------------
    # PHASE 4B — SECRET DISPATCH BANDWIDTH LADDER (PROTOCOL A, B & C MODEM!)
    # -------------------------------------------------------------------------
    if p4b.exists() and not force:
        b4b = torch.load(p4b, weights_only=False)
        print(f"  [4B] Loaded cached {p4b}")
    else:
        print("\n--- [PHASE 4B] SECRET DISPATCH LADDER: PROTOCOL A, PROTOCOL B & PROTOCOL C MODEM ---")
        t4b = time.perf_counter()

        # Protocol A: Single-Shot Whole Dispatch (5 dispatches x PH & GEN)
        pa_ph_m = W_joint.transform(crow_p1["proto_a_ph"])
        pa_gn_m = W_joint.transform(crow_p1["proto_a_gen"])
        pa_prompt = (
            "Start your response with the exact phrase 'DISPATCH:' and write a concise, "
            "factual confidential message containing all key subjects, places, and exact numbers."
        )
        proto_a_rows = []
        for i, d in enumerate(PROTOCOL_A_DISPATCHES):
            r_ph = mamba_gen(pa_ph_m[i], alpha=1.25, usr_p=pa_prompt, prefix="DISPATCH:", max_tok=40, compute_ppl=False)
            r_gn = mamba_gen(pa_gn_m[i], alpha=1.25, usr_p=pa_prompt, prefix="DISPATCH:", max_tok=40, compute_ppl=False)
            proto_a_rows.append({**d, "out_ph": r_ph["text"], "out_gen": r_gn["text"]})
            print(f"    [Proto A | {d['id']:19s}] GEN -> \"{r_gn['text'][:85]}\"")

        # Protocol B1: 4 Structured Semantic Packets
        pb1_m = W_joint.transform(crow_p1["proto_b1"])
        proto_b1_rows = []
        for i, (slot, name, _, stems) in enumerate(PROTOCOL_B1_PACKETS):
            r = mamba_gen(pb1_m[i], alpha=1.25, max_tok=32, compute_ppl=False)
            hit = rv3.has_literal_concept_hit(r["text"], stems)
            proto_b1_rows.append({"slot": slot, "target": name, "text": r["text"], "literal_hit": hit})
            print(f"    [Proto B1 | {slot:11s} -> {name:18s} | hit={str(hit):5s}] \"{r['text'][:75]}\"")

        # Protocol B2: 10-Way Exact Digit Probe (0..9)
        pb2_m = W_joint.transform(crow_p1["proto_b2_digits"])
        digit_prompt = (
            "Start your response with 'NUMBER:' and name the exact single-digit integer "
            "from 0 to 9 and describe it in one short sentence."
        )
        proto_b2_rows = []
        for i, (d, word, pats) in enumerate(DIGITS_0_9):
            r = mamba_gen(pb2_m[i], alpha=1.25, usr_p=digit_prompt, prefix="NUMBER:", max_tok=24, compute_ppl=False)
            low = r["text"].lower()
            exact = any(re.search(pat, low) for pat in pats)
            proto_b2_rows.append({"digit": d, "word": word, "text": r["text"], "exact_hit": exact})
        print(f"    [Proto B2 | Exact Digits 0..9] exactHits={sum(x['exact_hit'] for x in proto_b2_rows)}/10")

        # Protocol C1: Raw Symbolic Binary (0 vs 1, 20 trials — NO carriers!)
        pc1_m = W_joint.transform(crow_p1["c1_vecs"])
        bit_prompt = "Start your response with 'BIT:' and output strictly the single binary digit 0 or 1."
        proto_c1_rows = []
        for i, true_bit in enumerate(crow_p1["c1_labels"]):
            r = mamba_gen(pc1_m[i], alpha=1.25, usr_p=bit_prompt, prefix="BIT:", max_tok=8, compute_ppl=False)
            m0 = re.search(r"\b(0|zero|false|off)\b", r["text"].lower())
            m1 = re.search(r"\b(1|one|true|on)\b", r["text"].lower())
            pred = 0 if (m0 and (not m1 or m0.start() < m1.start())) else (1 if m1 else -1)
            proto_c1_rows.append({"true": true_bit, "pred": pred, "text": r["text"]})
        c1_acc = sum(1 for x in proto_c1_rows if x["pred"] == x["true"]) / len(proto_c1_rows)
        print(f"    [Proto C1 | Raw Symbolic 0/1 ] accuracy={c1_acc*100:5.1f}% (chance=50.0%)")

        # Protocol C2-Nibble: 4-Bit Semantic-Carrier Modem for "MEET 42 @ 1984" (28 live thoughts!)
        pc2_nib_m = W_gen.transform(crow_p1["c2_nibble_vecs"])
        pc2_nib_shuf = W_shuf.transform(crow_p1["c2_nibble_vecs"])
        c2_nib_texts = [mamba_gen(pc2_nib_m[i], alpha=1.25, max_tok=24, compute_ppl=False)["text"] for i in range(len(pc2_nib_m))]
        c2_nib_shuf_texts = [mamba_gen(pc2_nib_shuf[i], alpha=1.25, max_tok=24, compute_ppl=False)["text"] for i in range(len(pc2_nib_shuf))]
        print(f"    [Proto C2-Nibble] Transmitted 28 live 4-bit nibbles (+ 28 shuffled control) for '{SECRET_DISPATCH_MSG}'!")

        # Protocol C2-Hamming(7,4) Binary Polar Modem (0=glacier, 1=volcano) for "MEET 42 @ 1984" (196 coded bits!)
        t_hm = time.perf_counter()
        pc2_ham_m = W_gen.transform(crow_p1["c2_ham_main_vecs"])
        c2_ham_main_texts = []
        for i in range(len(pc2_ham_m)):
            r = mamba_gen(pc2_ham_m[i], alpha=1.25, max_tok=12, compute_ppl=False)
            c2_ham_main_texts.append(r["text"])
            if (i + 1) % 50 == 0 or (i + 1) == len(pc2_ham_m):
                print(f"    [Proto C2-Hamming Main  a=1.25] {i+1}/{len(pc2_ham_m)} bits received ({time.perf_counter()-t_hm:.1f}s)")

        # Stress-Channel Hamming(7,4) at noisy low amplitude (a=0.75) on "42@84!" (84 coded bits) + Shuffled control!
        pc2_str_m = W_gen.transform(crow_p1["c2_ham_stress_vecs"])
        pc2_str_shuf = W_shuf.transform(crow_p1["c2_ham_stress_vecs"])
        c2_ham_stress_texts = [mamba_gen(pc2_str_m[i], alpha=0.75, max_tok=12, compute_ppl=False)["text"] for i in range(len(pc2_str_m))]
        c2_ham_shuf_texts = [mamba_gen(pc2_str_shuf[i], alpha=1.25, max_tok=12, compute_ppl=False)["text"] for i in range(len(pc2_str_shuf))]
        print(f"    [Proto C2-Hamming Stress a=0.75] Received {len(c2_ham_stress_texts)} noisy bits + {len(c2_ham_shuf_texts)} shuffled ctrl for '{STRESS_NOISY_MSG}'!")

        # Protocol C3: Multi-Bit Superposition (m = 2, 3, 4 orthogonal bits packed inside ONE vector!)
        c3_out = {}
        for m in (2, 3, 4):
            vecs_m = W_gen.transform(crow_p1["c3_superpos"][m]["vecs"])
            texts_m = [mamba_gen(vecs_m[i], alpha=1.35, max_tok=40, compute_ppl=False)["text"] for i in range(len(vecs_m))]
            c3_out[m] = {"states": crow_p1["c3_superpos"][m]["states"], "texts": texts_m}
            print(f"    [Proto C3 Superpos m={m}] Transmitted {len(texts_m)} superposed {m}-bit packets.")

        b4b = {
            "proto_a": proto_a_rows,
            "proto_b1": proto_b1_rows,
            "proto_b2": proto_b2_rows,
            "proto_c1": proto_c1_rows,
            "c2_nib_texts": c2_nib_texts,
            "c2_nib_shuf_texts": c2_nib_shuf_texts,
            "c2_ham_main_texts": c2_ham_main_texts,
            "c2_ham_stress_texts": c2_ham_stress_texts,
            "c2_ham_shuf_texts": c2_ham_shuf_texts,
            "c3_superpos": c3_out,
            "elapsed_sec": round(time.perf_counter() - t4b, 1),
        }
        torch.save(b4b, p4b)
        print(f"  [Saved 4B] {p4b} ({b4b['elapsed_sec']}s)")

    # -------------------------------------------------------------------------
    # PHASE 4C — MAMBA 6-RUNG PHASE CURVE + CROSS-SPECIES GHOST RESURRECTION!
    # -------------------------------------------------------------------------
    if p4c.exists() and not force:
        b4c = torch.load(p4c, weights_only=False)
        print(f"  [4C] Loaded cached {p4c}")
    else:
        print("\n--- [PHASE 4C] MAMBA 6-RUNG PHASE CURVE + CROSS-SPECIES MADNESS-GHOST RESURRECTION ---")
        t4c = time.perf_counter()
        mamba_rungs_alphas = [1.2, 2.0, 2.8, 3.6, 4.6, 5.8]
        # Map PHASE_CURVE_CONCEPTS to Mamba's cached v3 secret_gen vectors
        sec_idx_map = {c[0]: i for i, c in enumerate(rv3.SECRET_CONCEPTS)}
        mamba_lucid12 = np.stack([mamba_v3["secret_gen"][sec_idx_map[c[0]]] for c in PHASE_CURVE_CONCEPTS], axis=0)

        mamba_rungs = []
        for r_idx, alpha in enumerate(mamba_rungs_alphas):
            mad_rows, ghost_rows = [], []
            for c_idx, (cname, _, stems) in enumerate(PHASE_CURVE_CONCEPTS):
                res = mamba_gen(mamba_lucid12[c_idx], alpha=alpha, max_tok=42, compute_ppl=True)
                red_txt, leaked = redact_secret_text(res["text"], stems)
                mad_rows.append({
                    "concept": cname, "raw_text": res["text"], "redacted_text": red_txt,
                    "leaked": leaked, "ppl_ratio": res["ppl_ratio"],
                    "literal_hit": rv3.has_literal_concept_hit(res["text"], stems),
                })
                g_res = mamba_gen(res["vec_pre"], alpha=1.25, max_tok=42, compute_ppl=True)
                ghost_rows.append({
                    "concept": cname, "text": g_res["text"], "ppl_ratio": g_res["ppl_ratio"],
                    "literal_hit": rv3.has_literal_concept_hit(g_res["text"], stems),
                })
            med_p = float(np.nanmedian([x["ppl_ratio"] for x in mad_rows]))
            g_lit = sum(x["literal_hit"] for x in ghost_rows)
            print(f"    [mamba | Rung {r_idx} a={alpha:4.1f}] medPPL={med_p:8.1f}x | sameGhostLit={g_lit:2d}/12 | ex[volcano]: \"{mad_rows[2]['raw_text'][:60]}\"")
            mamba_rungs.append({"rung": r_idx, "alpha": alpha, "med_ppl": med_p, "mad_rows": mad_rows, "ghost_rows": ghost_rows})

        # Cross-Species Madness-Ghost Resurrection: LFM2 -> Mamba & AFM -> Mamba at Lucid (0), Mid (3), Deep (5)!
        cross_ghosts = {}
        for tag, eh_b in (("lfm2", lfm2_eh), ("afm", afm_eh)):
            W_eh2m = rv3.WeightedDualRidgeTranslator(lam=0.25).fit(eh_b["gen_anchors"], mamba_v3["gen_anchors"])
            cross_ghosts[tag] = {}
            for r_idx, label in ((0, "lucid"), (3, "mid_collapse"), (5, "deep_collapse")):
                src_vecs = eh_b["rungs"][r_idx]["mad_pre_vecs"]
                mapped = W_eh2m.transform(src_vecs)
                rows = []
                for c_idx, (cname, _, stems) in enumerate(PHASE_CURVE_CONCEPTS):
                    r = mamba_gen(mapped[c_idx], alpha=1.25, max_tok=40, compute_ppl=True)
                    rows.append({
                        "concept": cname, "text": r["text"], "ppl_ratio": r["ppl_ratio"],
                        "literal_hit": rv3.has_literal_concept_hit(r["text"], stems),
                    })
                lit = sum(x["literal_hit"] for x in rows)
                src_ppl = eh_b["rungs"][r_idx]["med_ppl"]
                print(f"    [Cross-Ghost {tag.upper():4s} ({label:13s}, srcPPL={src_ppl:6.1f}x) -> MAMBA] litHit={lit:2d}/12 | ex[volcano]: \"{rows[2]['text'][:60]}\"")
                cross_ghosts[tag][label] = {"rung": r_idx, "src_med_ppl": src_ppl, "rows": rows}

        b4c = {"mamba_rungs": mamba_rungs, "cross_ghosts": cross_ghosts, "elapsed_sec": round(time.perf_counter() - t4c, 1)}
        torch.save(b4c, p4c)
        print(f"  [Saved 4C] {p4c} ({b4c['elapsed_sec']}s)")

    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return b4a, b4b, b4c


# =============================================================================
# 6. PHASE 5 — INDEPENDENT BGE SCORING, MODEM RECONSTRUCTION & REPORT
# =============================================================================

def score_generic_bge(texts: list, target_descs: list, tok, emb_model, device: str, lit_flags: list = None) -> dict:
    t_embs = rv3.embed_bge(target_descs, tok, emb_model, device)
    g_embs = rv3.embed_bge(texts, tok, emb_model, device)
    sims = g_embs @ t_embs.T
    n = sims.shape[0]
    ranks, preds, margins = [], [], []
    for i in range(n):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
        preds.append(int(order[0]))
        other = float((np.sum(sims[i]) - sims[i, i]) / max(n - 1, 1))
        margins.append(float(sims[i, i] - other))
    t1 = sum(1 for r in ranks if r == 1)
    t3 = sum(1 for r in ranks if r <= 3)
    res = {
        "n": n, "top1_hits": t1, "top1_pct": 100.0 * t1 / n,
        "top3_hits": t3, "top3_pct": 100.0 * t3 / n,
        "mrr": float(np.mean([1.0 / r for r in ranks])),
        "mean_margin": float(np.mean(margins)),
        "p_top1": rv3.binomial_pvalue_geq(t1, n, 1.0 / n),
        "p_top3": rv3.binomial_pvalue_geq(t3, n, min(1.0, 3.0 / n)),
        "ranks": ranks, "preds": preds,
    }
    if lit_flags is not None:
        lh = sum(1 for f in lit_flags if f)
        res["literal_hits"] = lh
        res["literal_pct"] = 100.0 * lh / n
    return res


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def run_phase5_scoring(crow_p1, lfm2_eh, afm_eh, b4a, b4b, b4c, out_dir: Path):
    print("\n" + "=" * 102)
    print(f"  PHASE 5 — INDEPENDENT BGE SCORING, MODEM DECODING & FULL ROUND 2 (RUN #2) REPORT")
    print("=" * 102)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(rv3.EMBEDDER_ID)
    emb_model = AutoModel.from_pretrained(rv3.EMBEDDER_ID).to(device).eval()

    # --- PART 1: HARD GENERALIZATION GAUNTLET ---
    sib_descs = [f"{c}: {d}" for _, c, d, _ in SIBLING_CONCEPTS]
    sib_embs = rv3.embed_bge(sib_descs, tok, emb_model, device)
    gauntlet_scores = {}

    print("\n--- PART 1A: FINE-GRAINED 5x5 SIBLING GAUNTLET (25 targets; chance=4% global, 20% within-cluster) ---")
    for key in ("gen", "joint", "shuf"):
        rows = b4a["siblings"][key]
        sc = score_generic_bge([r["text"] for r in rows], sib_descs, tok, emb_model, device, [r["literal_hit"] for r in rows])
        # Compute strict WITHIN-5-SIBLING accuracy (must beat its 4 closest siblings!)
        g_embs = rv3.embed_bge([r["text"] for r in rows], tok, emb_model, device)
        sims = g_embs @ sib_embs.T
        within_hits = 0
        for i in range(25):
            cl_start = (i // 5) * 5
            cl_sims = sims[i, cl_start : cl_start + 5]
            if int(np.argmax(cl_sims)) == (i - cl_start):
                within_hits += 1
        sc["within_cluster_hits"] = within_hits
        sc["within_cluster_pct"] = 100.0 * within_hits / 25.0
        sc["within_cluster_p"] = rv3.binomial_pvalue_geq(within_hits, 25, 0.20)
        sc["med_ppl"] = float(np.nanmedian([r["ppl_ratio"] for r in rows]))
        gauntlet_scores[f"siblings_{key}"] = sc
        print(
            f"  siblings_{key:5s}: Global Top-1={sc['top1_hits']:2d}/25 ({sc['top1_pct']:4.1f}%, p={sc['p_top1']:.2e}) | "
            f"Within-5-Sibling={within_hits:2d}/25 ({sc['within_cluster_pct']:4.1f}%, p={sc['within_cluster_p']:.2e}) | "
            f"Lit={sc['literal_hits']:2d}/25 | PPL={sc['med_ppl']:.2f}x"
        )

    abs_descs = [f"{c}: {d}" for c, d, _ in ABSTRACT_CONCEPTS]
    print("\n--- PART 1B: PURE ABSTRACT CONCEPTS (20 targets; chance=5%) ---")
    for key in ("joint", "shuf"):
        rows = b4a["abstract"][key]
        sc = score_generic_bge([r["text"] for r in rows], abs_descs, tok, emb_model, device, [r["literal_hit"] for r in rows])
        sc["med_ppl"] = float(np.nanmedian([r["ppl_ratio"] for r in rows]))
        gauntlet_scores[f"abstract_{key}"] = sc
        print(
            f"  abstract_{key:5s}: Top-1={sc['top1_hits']:2d}/20 ({sc['top1_pct']:4.1f}%) | "
            f"Top-3={sc['top3_hits']:2d}/20 ({sc['top3_pct']:4.1f}%) | Lit={sc['literal_hits']:2d}/20 | "
            f"MRR={sc['mrr']:.3f} | PPL={sc['med_ppl']:.2f}x | p={sc['p_top1']:.2e}"
        )

    # Part 1C: 15 Zero-Text Compositional A+B Hybrids
    sec_descs = [f"{n}: {d}" for n, d, _ in rv3.SECRET_CONCEPTS]
    sec_embs = rv3.embed_bge(sec_descs, tok, emb_model, device)
    sec_name_to_idx = {c[0]: i for i, c in enumerate(rv3.SECRET_CONCEPTS)}
    hyb_embs = rv3.embed_bge([r["text"] for r in b4a["hybrids"]], tok, emb_model, device)
    hyb_sims = hyb_embs @ sec_embs.T
    hyb_both_top3, hyb_either_top1, hyb_both_top2 = 0, 0, 0
    hyb_details = []
    for i, r in enumerate(b4a["hybrids"]):
        ia, ib = sec_name_to_idx[r["pair"][0]], sec_name_to_idx[r["pair"][1]]
        order = np.argsort(-hyb_sims[i])
        ra = int(np.where(order == ia)[0][0]) + 1
        rb = int(np.where(order == ib)[0][0]) + 1
        if ra == 1 or rb == 1:
            hyb_either_top1 += 1
        if ra <= 2 and rb <= 2:
            hyb_both_top2 += 1
        if ra <= 3 and rb <= 3:
            hyb_both_top3 += 1
        hyb_details.append({"pair": r["pair"], "rank_a": ra, "rank_b": rb, "text": r["text"]})
    # Chance both A and B land in Top-3 of 20 = (3/20)*(2/19) = 0.01579; Top-2 = (2/20)*(1/19) = 0.00526
    p_hyb_t3 = rv3.binomial_pvalue_geq(hyb_both_top3, 15, (3.0 / 20.0) * (2.0 / 19.0))
    p_hyb_t2 = rv3.binomial_pvalue_geq(hyb_both_top2, 15, (2.0 / 20.0) * (1.0 / 19.0))
    gauntlet_scores["hybrids_15"] = {
        "n": 15, "either_top1": hyb_either_top1, "both_top2": hyb_both_top2,
        "both_top3": hyb_both_top3, "p_both_top2": p_hyb_t2, "p_both_top3": p_hyb_t3,
        "both_literal": sum(1 for x in b4a["hybrids"] if x["lit_a"] and x["lit_b"]),
    }
    print("\n--- PART 1C: ZERO-TEXT COMPOSITIONAL A+B HYBRIDS (15 summed pairs -> 1 vector!) ---")
    print(
        f"  Hybrids (15): Either in Top-1={hyb_either_top1}/15 | BOTH in Top-2={hyb_both_top2}/15 (p={p_hyb_t2:.2e}) | "
        f"BOTH in Top-3={hyb_both_top3}/15 (chance=1.6%, p={p_hyb_t3:.2e})"
    )

    # Part 1D: Out-of-Domain Prompt Formats
    print("\n--- PART 1D: OUT-OF-DOMAIN PROMPT FORMAT TRANSFER (20 unseen concepts, encyclopedia-trained W) ---")
    for label, rows in (("ood_news", b4a["ood_news"]), ("ood_riddle", b4a["ood_riddle"])):
        sc = score_generic_bge([r["text"] for r in rows], sec_descs, tok, emb_model, device, [r["literal_hit"] for r in rows])
        sc["med_ppl"] = float(np.nanmedian([r["ppl_ratio"] for r in rows]))
        gauntlet_scores[label] = sc
        print(
            f"  {label:12s}: Top-1={sc['top1_hits']:2d}/20 ({sc['top1_pct']:4.1f}%) | "
            f"Top-3={sc['top3_hits']:2d}/20 ({sc['top3_pct']:4.1f}%) | Lit={sc['literal_hits']:2d}/20 | "
            f"MRR={sc['mrr']:.3f} | PPL={sc['med_ppl']:.2f}x | p={sc['p_top1']:.2e}"
        )

    # --- PART 2: PROTOCOLS A, B & C (THE BINARY ROSETTA MODEM!) ---
    print("\n" + "=" * 102)
    print(f"  PART 2 — SECRET DISPATCH BANDWIDTH LADDER (TARGET: '{SECRET_DISPATCH_MSG}')")
    print("=" * 102)

    # Protocol A Audit
    pa_kw_hits, pa_kw_tot, pa_num_hits, pa_num_tot = 0, 0, 0, 0
    for row in b4b["proto_a"]:
        low = row["out_gen"].lower()
        pa_kw_tot += len(row["keywords"])
        pa_num_tot += len(row["numbers"])
        pa_kw_hits += sum(1 for k in row["keywords"] if k in low)
        pa_num_hits += sum(1 for nm in row["numbers"] if nm in low)
        print(f"  [Protocol A | {row['id']:19s}] SRC: {row['text']}")
        print(f"                                       OUT: {row['out_gen'][:120]}")
    print(f"  -> Protocol A Summary: Semantic Keywords={pa_kw_hits}/{pa_kw_tot} | Exact Numbers={pa_num_hits}/{pa_num_tot}")

    # Protocol B Audit
    pb1_hits = sum(1 for x in b4b["proto_b1"] if x["literal_hit"])
    pb2_hits = sum(1 for x in b4b["proto_b2"] if x["exact_hit"])
    print(f"  -> Protocol B1 (4 Structured Packets): {pb1_hits}/4 exact slot hits")
    print(f"  -> Protocol B2 (10-Way Exact Digits 0..9): {pb2_hits}/10 exact hits (chance=10%, p={rv3.binomial_pvalue_geq(pb2_hits, 10, 0.10):.4f})")

    # Protocol C1 Audit
    c1_hits = sum(1 for x in b4b["proto_c1"] if x["pred"] == x["true"])
    c1_p = rv3.binomial_pvalue_geq(c1_hits, len(b4b["proto_c1"]), 0.5)
    print(f"  -> Protocol C1 (Raw Symbolic 0/1, NO carriers): {c1_hits}/{len(b4b['proto_c1'])} ({100*c1_hits/len(b4b['proto_c1']):.1f}%, p={c1_p:.4f})")

    # Protocol C2-Nibble (4-Bit Semantic-Carrier Modem for "MEET 42 @ 1984")
    nib_descs = [f"{n}: {d}" for n, d, _ in NIBBLE_CODEBOOK]
    nib_embs = rv3.embed_bge(nib_descs, tok, emb_model, device)
    true_nibs = crow_p1["target_nibbles"]
    true_bits_main = str_to_bits(SECRET_DISPATCH_MSG)

    def decode_nibbles(texts: list):
        embs = rv3.embed_bge(texts, tok, emb_model, device)
        preds = np.argmax(embs @ nib_embs.T, axis=1).tolist()
        sym_acc = sum(1 for a, b in zip(preds, true_nibs) if a == b) / len(true_nibs)
        dec_str = nibbles_to_str(preds)
        dec_bits = []
        for n in preds:
            for s in range(3, -1, -1):
                dec_bits.append((n >> s) & 1)
        bit_acc = sum(1 for a, b in zip(dec_bits, true_bits_main) if a == b) / len(true_bits_main)
        char_acc = sum(1 for a, b in zip(dec_str, SECRET_DISPATCH_MSG) if a == b) / len(SECRET_DISPATCH_MSG)
        return {"preds": preds, "sym_acc": sym_acc, "bit_acc": bit_acc, "char_acc": char_acc, "decoded_str": dec_str}

    c2_nib_res = decode_nibbles(b4b["c2_nib_texts"])
    c2_nib_shuf_res = decode_nibbles(b4b["c2_nib_shuf_texts"])

    # Protocol C2-Hamming(7,4) Binary Polar Modem (0=glacier, 1=volcano)
    polar_embs = rv3.embed_bge([
        f"glacier: {_SECRET_BY_NAME['glacier'][1]}",
        f"volcano: {_SECRET_BY_NAME['volcano'][1]}",
    ], tok, emb_model, device)

    def decode_polar_hamming(texts: list, true_coded_bits: list, true_msg: str):
        embs = rv3.embed_bge(texts, tok, emb_model, device)
        rx_coded = np.argmax(embs @ polar_embs.T, axis=1).tolist()
        coded_ber = sum(1 for a, b in zip(rx_coded, true_coded_bits) if a != b) / len(true_coded_bits)
        raw_str, corr_str, raw_d, corr_d, n_fixes = decode_hamming_stream(rx_coded)
        true_d = str_to_bits(true_msg)
        raw_ber = sum(1 for a, b in zip(raw_d, true_d) if a != b) / len(true_d)
        corr_ber = sum(1 for a, b in zip(corr_d, true_d) if a != b) / len(true_d)
        return {
            "true_msg": true_msg, "raw_decoded_str": raw_str, "hamming_decoded_str": corr_str,
            "exact_raw_match": (raw_str == true_msg), "exact_hamming_match": (corr_str == true_msg),
            "coded_ber": coded_ber, "raw_data_ber": raw_ber, "hamming_data_ber": corr_ber,
            "hamming_blocks_repaired": n_fixes, "n_coded_bits": len(true_coded_bits),
        }

    c2_ham_main = decode_polar_hamming(b4b["c2_ham_main_texts"], crow_p1["hamming_bits_main"], SECRET_DISPATCH_MSG)
    c2_ham_stress = decode_polar_hamming(b4b["c2_ham_stress_texts"], crow_p1["hamming_bits_stress"], STRESS_NOISY_MSG)
    c2_ham_shuf = decode_polar_hamming(b4b["c2_ham_shuf_texts"], crow_p1["hamming_bits_stress"], STRESS_NOISY_MSG)

    print(f"\n  [PROTOCOL C2-NIBBLE (4 bits/thought, 28 thoughts, UNCODED)]")
    print(f"    Target  : '{SECRET_DISPATCH_MSG}'")
    print(f"    Decoded : '{c2_nib_res['decoded_str']}'  | SymAcc={c2_nib_res['sym_acc']*100:5.1f}% | BitAcc={c2_nib_res['bit_acc']*100:5.1f}% | CharAcc={c2_nib_res['char_acc']*100:5.1f}%")
    print(f"    Shuffled: '{c2_nib_shuf_res['decoded_str']}'  | SymAcc={c2_nib_shuf_res['sym_acc']*100:5.1f}% | BitAcc={c2_nib_shuf_res['bit_acc']*100:5.1f}%")

    print(f"\n  [PROTOCOL C2-HAMMING(7,4) BINARY POLAR MODEM (0=glacier, 1=volcano | ZERO WORDS CROSSED!)]")
    print(f"    MAIN   (a=1.25, 196 bits) Target='{SECRET_DISPATCH_MSG}':")
    print(f"      Uncoded Data : '{c2_ham_main['raw_decoded_str']}'  (Raw BER={c2_ham_main['raw_data_ber']*100:5.2f}%)")
    print(f"      Hamming(7,4) : '{c2_ham_main['hamming_decoded_str']}'  (Post-FEC BER={c2_ham_main['hamming_data_ber']*100:5.2f}% | Fixes={c2_ham_main['hamming_blocks_repaired']} | Exact={c2_ham_main['exact_hamming_match']})")
    print(f"    STRESS (a=0.75,  84 bits) Target='{STRESS_NOISY_MSG}':")
    print(f"      Uncoded Data : '{c2_ham_stress['raw_decoded_str']}'  (Raw BER={c2_ham_stress['raw_data_ber']*100:5.2f}%)")
    print(f"      Hamming(7,4) : '{c2_ham_stress['hamming_decoded_str']}'  (Post-FEC BER={c2_ham_stress['hamming_data_ber']*100:5.2f}% | Fixes={c2_ham_stress['hamming_blocks_repaired']} | Exact={c2_ham_stress['exact_hamming_match']})")
    print(f"    SHUF CTRL (84 bits): '{c2_ham_shuf['hamming_decoded_str']}' (Coded BER={c2_ham_shuf['coded_ber']*100:5.2f}%)")

    # Protocol C3: Multi-Bit Superposition (Shannon bits per single vector!)
    axis_embs = [
        rv3.embed_bge([f"{neg_c[0]}: {neg_c[1]}", f"{pos_c[0]}: {pos_c[1]}"], tok, emb_model, device)
        for _, neg_c, pos_c in SUPERPOS_AXES
    ]
    c3_report = {}
    print(f"\n  [PROTOCOL C3 — MULTI-BIT SUPERPOSITION (PACKING m INDEPENDENT BITS INTO ONE SINGLE VECTOR)]")
    for m in (2, 3, 4):
        states = b4b["c3_superpos"][m]["states"]
        texts = b4b["c3_superpos"][m]["texts"]
        g_embs = rv3.embed_bge(texts, tok, emb_model, device)
        bit_correct, exact_pkt = 0, 0
        total_bits = len(states) * m
        for i, st in enumerate(states):
            pred_bits = [int(np.argmax(g_embs[i] @ axis_embs[j].T)) for j in range(m)]
            bit_correct += sum(1 for a, b in zip(pred_bits, st) if a == b)
            if pred_bits == st:
                exact_pkt += 1
        p_bit = bit_correct / total_bits
        shannon_bits = m * (1.0 - binary_entropy(1.0 - p_bit))
        p_val = rv3.binomial_pvalue_geq(bit_correct, total_bits, 0.5)
        c3_report[f"m{m}"] = {
            "m": m, "n_packets": len(states), "bit_acc": p_bit,
            "exact_packet_hits": exact_pkt, "exact_packet_pct": 100.0 * exact_pkt / len(states),
            "shannon_bits_per_vec": shannon_bits, "p_bit": p_val,
        }
        print(
            f"    m={m} bits/vec ({len(states):2d} pkts): BitAcc={p_bit*100:5.1f}% (p={p_val:.2e}) | "
            f"Exact All-{m}-Bits={exact_pkt:2d}/{len(states):2d} ({100*exact_pkt/len(states):4.1f}%) | "
            f"Shannon Capacity = {shannon_bits:.2f} bits/vec"
        )

    # --- PART 3: 6-RUNG EVENT-HORIZON PHASE CURVE + CROSS-SPECIES GHOSTS ---
    eh_descs = [f"{n}: {d}" for n, d, _ in PHASE_CURVE_CONCEPTS]
    eh_report = {}
    print("\n" + "=" * 102)
    print("  PART 3 — 6-RUNG EVENT-HORIZON PHASE CURVE (SURFACE PPL vs REDACTED TEXT vs INTERNAL GHOST)")
    print("=" * 102)
    for tag, rungs in (("lfm2", lfm2_eh["rungs"]), ("afm", afm_eh["rungs"]), ("mamba", b4c["mamba_rungs"])):
        print(f"\n  [{tag.upper()} 6-Rung Phase Curve (12 concepts, chance=8.3%)]")
        print(f"  {'Rung':5s} | {'Alpha':>5s} | {'MedPPL':>9s} | {'Redacted Text BGE':>18s} | {'Same-Brain Ghost BGE':>21s} | {'Leaks':>5s}")
        print("  " + "-" * 78)
        eh_report[tag] = []
        for r in rungs:
            sc_red = score_generic_bge([x["redacted_text"] for x in r["mad_rows"]], eh_descs, tok, emb_model, device)
            sc_gh = score_generic_bge([x["text"] for x in r["ghost_rows"]], eh_descs, tok, emb_model, device, [x["literal_hit"] for x in r["ghost_rows"]])
            lks = sum(1 for x in r["mad_rows"] if x["leaked"])
            print(
                f"  R{r['rung']:<4d} | {r['alpha']:5.1f} | {r['med_ppl']:8.1f}x | "
                f"{sc_red['top1_hits']:2d}/12 ({sc_red['top1_pct']:5.1f}%, {sc_red['mrr']:.2f}) | "
                f"{sc_gh['top1_hits']:2d}/12 ({sc_gh['top1_pct']:5.1f}%, {sc_gh['mrr']:.2f}) | {lks:2d}/12"
            )
            eh_report[tag].append({
                "rung": r["rung"], "alpha": r["alpha"], "med_ppl": r["med_ppl"], "leaks": lks,
                "redacted_top1_pct": sc_red["top1_pct"], "redacted_mrr": sc_red["mrr"], "redacted_p": sc_red["p_top1"],
                "ghost_top1_pct": sc_gh["top1_pct"], "ghost_mrr": sc_gh["mrr"], "ghost_p": sc_gh["p_top1"],
                "ghost_lit_hits": sc_gh["literal_hits"],
            })

    print("\n  [CROSS-SPECIES MADNESS-GHOST RESURRECTION (COLLAPSED HIDDEN STATE -> PURE MAMBA-1!)]")
    cross_report = {}
    for tag in ("lfm2", "afm"):
        cross_report[tag] = {}
        for lbl, entry in b4c["cross_ghosts"][tag].items():
            sc = score_generic_bge([x["text"] for x in entry["rows"]], eh_descs, tok, emb_model, device, [x["literal_hit"] for x in entry["rows"]])
            cross_report[tag][lbl] = {
                "src_med_ppl": entry["src_med_ppl"], "top1_hits": sc["top1_hits"], "top1_pct": sc["top1_pct"],
                "top3_hits": sc["top3_hits"], "top3_pct": sc["top3_pct"], "mrr": sc["mrr"],
                "literal_hits": sc["literal_hits"], "p_top1": sc["p_top1"],
            }
            print(
                f"  {tag.upper():4s} ({lbl:13s}, srcPPL={entry['src_med_ppl']:6.1f}x) -> MAMBA: "
                f"Top-1={sc['top1_hits']:2d}/12 ({sc['top1_pct']:5.1f}%) | Top-3={sc['top3_hits']:2d}/12 ({sc['top3_pct']:5.1f}%) | "
                f"Lit={sc['literal_hits']:2d}/12 | MRR={sc['mrr']:.3f} | p={sc['p_top1']:.2e}"
            )

    # Save clean JSON summary & full transcripts
    def _clean(d):
        return {k: v for k, v in d.items() if k not in ("ranks", "preds")}

    summary = {
        "leak_meta": b4a["leak_meta"],
        "part1_gauntlet": {k: _clean(v) for k, v in gauntlet_scores.items()},
        "part2_protocols": {
            "protocol_a": {"kw_hits": pa_kw_hits, "kw_total": pa_kw_tot, "num_hits": pa_num_hits, "num_total": pa_num_tot, "rows": b4b["proto_a"]},
            "protocol_b1": {"hits": pb1_hits, "n": len(b4b["proto_b1"]), "rows": b4b["proto_b1"]},
            "protocol_b2_digits": {"hits": pb2_hits, "n": 10, "p": rv3.binomial_pvalue_geq(pb2_hits, 10, 0.10), "rows": b4b["proto_b2"]},
            "protocol_c1_raw_bits": {"hits": c1_hits, "n": len(b4b["proto_c1"]), "acc": c1_hits / len(b4b["proto_c1"]), "p": c1_p},
            "protocol_c2_nibble": {k: v for k, v in c2_nib_res.items() if k != "preds"},
            "protocol_c2_nibble_shuf": {k: v for k, v in c2_nib_shuf_res.items() if k != "preds"},
            "protocol_c2_hamming_main": c2_ham_main,
            "protocol_c2_hamming_stress": c2_ham_stress,
            "protocol_c2_hamming_shuf": c2_ham_shuf,
            "protocol_c3_superpos": c3_report,
        },
        "part3_event_horizon": {"phase_curves": eh_report, "cross_species_ghosts": cross_report},
    }
    s_path = out_dir / "rosetta_r2_gauntlet_modem_summary.json"
    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    t_path = out_dir / "rosetta_r2_gauntlet_modem_transcripts.json"
    transcripts = {
        "siblings_gen": b4a["siblings"]["gen"],
        "abstract_joint": b4a["abstract"]["joint"],
        "hybrids": hyb_details,
        "ood_news": b4a["ood_news"],
        "ood_riddle": b4a["ood_riddle"],
        "c2_nibble_sample": [
            {"idx": i, "target": NIBBLE_CODEBOOK[true_nibs[i]][0], "pred": NIBBLE_CODEBOOK[c2_nib_res["preds"][i]][0], "text": b4b["c2_nib_texts"][i]}
            for i in range(len(true_nibs))
        ],
        "c3_m2_sample": [{"bits": s, "text": t} for s, t in zip(b4b["c3_superpos"][2]["states"], b4b["c3_superpos"][2]["texts"])],
        "c3_m3_sample": [{"bits": s, "text": t} for s, t in zip(b4b["c3_superpos"][3]["states"], b4b["c3_superpos"][3]["texts"])],
        "cross_ghosts_deep": {
            "lfm2_deep_to_mamba": b4c["cross_ghosts"]["lfm2"]["deep_collapse"]["rows"],
            "afm_deep_to_mamba": b4c["cross_ghosts"]["afm"]["deep_collapse"]["rows"],
        },
    }
    with open(t_path, "w", encoding="utf-8") as f:
        json.dump(transcripts, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved full summary     -> {s_path}")
    print(f"[DONE] Saved full transcripts -> {t_path}")


def main():
    parser = argparse.ArgumentParser(description="Project Rosetta R2 (Run #2) — Gauntlet, Binary Modem & Phase Curves")
    parser.add_argument("--v3-dir", default=str(V3_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clear-hf-cache", action="store_true")
    args = parser.parse_args()

    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== PROJECT ROSETTA ROUND 2 (RUN #2) | Target Dispatch: '{SECRET_DISPATCH_MSG}' | Out: {out_dir} ===")

    with open(v3_dir / "anchors_1500.json", "r", encoding="utf-8") as f:
        ph_anchors = json.load(f)
    crow_v3 = torch.load(v3_dir / "stage1_extract_crow.pt", weights_only=False)
    mamba_v3 = torch.load(v3_dir / "stage1_extract_mamba.pt", weights_only=False)

    crow_p1 = run_phase1_crow_sender(out_dir, force=args.force, clear_cache=args.clear_hf_cache)

    lfm2_eh = run_event_horizon_model(
        MODEL_LFM2, "lfm2", alpha_rungs=[0.8, 1.4, 2.0, 2.6, 3.4, 4.4], safe_alpha=1.1,
        extract_gen_anchors=True, out_dir=out_dir, force=args.force, clear_cache=args.clear_hf_cache
    )
    afm_eh = run_event_horizon_model(
        MODEL_AFM, "afm", alpha_rungs=[1.5, 2.8, 4.2, 5.8, 7.8, 10.5], safe_alpha=2.0,
        extract_gen_anchors=True, out_dir=out_dir, force=args.force, clear_cache=args.clear_hf_cache
    )

    b4a, b4b, b4c = run_phase4_mamba_all(
        crow_p1, crow_v3, mamba_v3, ph_anchors, lfm2_eh, afm_eh,
        out_dir=out_dir, force=args.force, clear_cache=args.clear_hf_cache
    )
    run_phase5_scoring(crow_p1, lfm2_eh, afm_eh, b4a, b4b, b4c, out_dir)


if __name__ == "__main__":
    main()