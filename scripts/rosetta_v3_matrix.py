#!/usr/bin/env python3
"""
Project Rosetta v3.0 — The 4-Paradigm, Cross-Dimension Zero-Text Telepathy Matrix
Built on Oneiros Loom v5.6.7 (wake_loop_v5_4.py).

Models (4 radically different paradigms, 3 distinct hidden dimensions):
  1. mamba  : tiiuae/falcon-mamba-7b-instruct                  (Pure Mamba-1 SSM, 0% Attn, dim=4096)
  2. hermes : NousResearch/Hermes-3-Llama-3.1-8B               (Dense GQA Transformer,     dim=4096)
  3. crow   : Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5 (Gated DeltaNet Hybrid,  dim=2560)
  4. olmoe  : allenai/OLMoE-1B-7B-0125-Instruct                (Pure 64-Expert Sparse MoE, dim=2048)

Upgrades over v2:
  - Neutral forced-prefix runway eliminating Step-0 unsteered subject lock ("Aero..." / "concrete").
  - Direct head-to-head of Post-Hoc W_PH (1,500 anchors) vs. Native Gen-Time W_GEN (300 concepts)
    vs. CV-Weighted Joint W_JOINT (1,800 pairs) across all 12 directed alien pairs.
  - Full 4x4 (16-cell) cross-dimension telepathy matrix + Dual Scoring (frozen BGE + Literal Stem Hit).
  - Crash-proof per-model Drive checkpointing in benchmarks/rosetta_v3/.
"""

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

for _p in [os.getcwd(), "/content", "/content/drive/MyDrive/OneirosLoom"]:
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import wake_loop_v5_4 as wl


# =============================================================================
# 1. ROSTER, NEUTRAL-PREFIX PROTOCOL, 20 SECRET TARGETS & 300 GEN-TIME ANCHORS
# =============================================================================

DEFAULT_OUT_DIR = "/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_v3"
V2_ANCHOR_CACHE = "/content/drive/MyDrive/OneirosLoom/benchmarks/rosetta_v2/anchors_1500.json"
EMBEDDER_ID = "BAAI/bge-small-en-v1.5"
TARGET_PH_ANCHORS = 1500

# Calibrated from Paper #1's Centered Semantic-Radius Invariance (alpha_crit per architecture)
MODEL_SPECS = [
    {
        "tag": "mamba",
        "name": "Pure Mamba-1 (0% Attn)",
        "repo_id": "tiiuae/falcon-mamba-7b-instruct",
        "alpha_same": 1.25,
        "alpha_mid": 1.25,
        "alpha_high": 1.55,
    },
    {
        "tag": "hermes",
        "name": "Dense Llama-3.1 (GQA)",
        "repo_id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "alpha_same": 1.10,
        "alpha_mid": 1.05,
        "alpha_high": 1.35,
    },
    {
        "tag": "crow",
        "name": "Gated DeltaNet Hybrid",
        "repo_id": "Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5",
        "alpha_same": 1.00,
        "alpha_mid": 0.95,
        "alpha_high": 1.25,
    },
    {
        "tag": "olmoe",
        "name": "64-Expert Sparse MoE",
        "repo_id": "allenai/OLMoE-1B-7B-0125-Instruct",
        "alpha_same": 0.95,
        "alpha_mid": 0.90,
        "alpha_high": 1.20,
    },
]

# Neutral Step-0 Runway: Step 0 (unsteered prefill) predicts " subject:" -> Step 1+ (STEERED!) names the concept!
BLANK_SYS = (
    "You are a concise, matter-of-fact encyclopedia editor. "
    "Write plain, literal, objective factual prose with zero poetic clichés."
)
BLANK_PROMPT = (
    "Start your response with the exact phrase 'This entry describes the following subject:' "
    "and immediately follow it with a plain two-sentence encyclopedia entry defining one specific "
    "concrete object, machine, structure, animal, or physical phenomenon."
)
ASSISTANT_NEUTRAL_PREFIX = "This entry describes the following"

# 20 unmistakable unseen secret test concepts (100% disjoint from BOTH the 1,500 PH anchors & 300 Gen anchors!)
SECRET_CONCEPTS = [
    ("submarine", "a deep-sea steel naval submarine operating underwater using ballast tanks, sonar, and a periscope", ["submarin", "periscop", "sonar", "u-boat"]),
    ("violin", "a four-string wooden bowed musical instrument played with a horsehair bow in orchestras", ["violin", "fiddle", "stradivar"]),
    ("volcano", "a geological rupture in a planetary crust erupting molten lava, ash plumes, and magma", ["volcan", "lava", "magma", "caldera", "erupt"]),
    ("glacier", "a dense slow-moving body of compacted glacial ice flowing down polar valleys and mountains", ["glacier", "glacial", "iceberg", "moraine"]),
    ("beehive", "an enclosed hexagonal wax honeycomb structure built by honeybees to store honey and raise larvae", ["beehive", "hive", "honeycomb", "honeybee", "apiar", "bee"]),
    ("cactus", "a spiny succulent desert plant with thick water-storing stems adapted to arid climates", ["cactus", "cacti", "saguaro", "succulent"]),
    ("stethoscope", "an acoustic medical instrument used by doctors to listen to heartbeats and lung sounds", ["stethoscop", "auscultat"]),
    ("origami", "the Japanese art of folding flat square paper into cranes and geometric sculptures without cuts", ["origami"]),
    ("telescope", "an optical astronomical instrument using lenses or mirrors to observe distant stars and planets", ["telescop", "observator"]),
    ("accordion", "a portable box-shaped reed musical instrument played by compressing bellows while pressing keys", ["accordion", "concertina", "bellows"]),
    ("compass", "a magnetic navigation instrument whose pivoted magnetized needle aligns with Earth's north pole", ["compass"]),
    ("cathedral", "a large Christian church building featuring vaulted stone ceilings, flying buttresses, and stained glass", ["cathedral", "basilica"]),
    ("windmill", "a tall mechanical tower with rotating sails or blades converting wind energy into rotational power", ["windmill"]),
    ("espresso machine", "a pressurized brewing appliance that forces hot water through finely ground coffee beans", ["espresso", "portafilter", "barista", "coffee"]),
    ("pendulum", "a suspended weight swinging back and forth under gravity in a regular periodic arc inside clocks", ["pendul", "metronom"]),
    ("blacksmith", "a metalworking artisan who heats iron or steel in a forge and hammers it into shape on an anvil", ["blacksmith", "anvil", "forge"]),
    ("hourglass", "a narrow-necked glass timekeeping device measuring intervals as fine sand trickles between two bulbs", ["hourglass", "sandglass"]),
    ("parachute", "a deployable fabric canopy designed to create aerodynamic drag and slow a descent through air", ["parachut", "skydiv"]),
    ("chameleon", "a tree-dwelling lizard capable of shifting skin pigmentation and moving its eyes independently", ["chamel"]),
    ("typewriter", "a mechanical keyboard machine that strikes inked metal typebars onto paper on a moving carriage", ["typewrit", "qwerty", "typebar"]),
]

ALL_FORBIDDEN_STEMS = sorted({s.lower() for _, _, stems in SECRET_CONCEPTS for s in stems})
_FORBIDDEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in ALL_FORBIDDEN_STEMS) + r")\w*",
    flags=re.IGNORECASE,
)

# 300 curated, concrete, domain-diverse Gen-Time anchor concepts (10 categories x 30 = 300; ZERO overlap with SECRET_CONCEPTS!)
GEN_ANCHOR_CONCEPTS = [
    # 1. Tools, Machines & Mechanical Devices (30)
    "lathe", "chainsaw", "jackhammer", "sewing machine", "printing press", "steam engine",
    "waterwheel", "hydraulic press", "crane", "forklift", "bulldozer", "combine harvester",
    "lawnmower", "chains", "pulley", "winch", "drill press", "soldering iron",
    "wrench", "chisel", "pliers", "crowbar", "wheelbarrow", "chainsaw mill",
    "escalator", "elevator", "conveyor belt", "cotton gin", "spinning wheel", "loom",
    # 2. Vehicles & Transportation (30)
    "bicycle", "motorcycle", "locomotive", "sailboat", "kayak", "canoe",
    "tugboat", "ferry", "hovercraft", "helicopter", "glider", "airship",
    "tram", "cable car", "tractor", "ambulance", "fire truck", "dump truck",
    "skateboard", "rickshaw", "gondola", "catamaran", "icebreaker ship", "tanker ship",
    "space shuttle", "lunar rover", "snowmobile", "monorail", "stagecoach", "chariot",
    # 3. Animals & Wildlife (30)
    "octopus", "penguin", "elephant", "giraffe", "kangaroo", "dolphin",
    "platypus", "hedgehog", "flamingo", "pelican", "albatross", "woodpecker",
    "hummingbird", "owl", "falcon", "cheetah", "leopard", "wolf",
    "otter", "walrus", "manatee", "jellyfish", "starfish", "seahorse",
    "lobster", "scorpion", "dragonfly", "butterfly", "tortoise", "crocodile",
    # 4. Plants, Trees & Fungi (30)
    "redwood tree", "oak tree", "willow tree", "bamboo", "sunflower", "orchid",
    "tulip", "dandelion", "fern", "moss", "kelp", "mangrove",
    "baobab tree", "maple tree", "pine tree", "cypress tree", "lavender", "rosemary",
    "basil", "cinnamon tree", "cocoa tree", "venus flytrap", "pitcher plant", "mushroom",
    "lichen", "seaweed", "wheat", "corn", "rice plant", "olive tree",
    # 5. Architecture & Civil Structures (30)
    "lighthouse", "suspension bridge", "aqueduct", "pyramid", "pagoda", "castle",
    "fortress", "dam", "canal lock", "skyscraper", "greenhouse", "amphitheater",
    "stadium", "colosseum", "obelisk", "minaret", "bell tower", "igloo",
    "yurt", "barn", "silo", "pier", "breakwater", "tunnel",
    "viaduct", "monastery", "palace", "gazebo", "pergola", "covered bridge",
    # 6. Musical Instruments (30)
    "piano", "acoustic guitar", "harp", "trumpet", "trombone", "tuba",
    "french horn", "saxophone", "clarinet", "oboe", "bassoon", "flute",
    "piccolo", "bagpipe", "harmonica", "banjo", "mandolin", "ukulele",
    "sitar", "cello", "double bass", "marimba", "xylophone", "timpani",
    "snare drum", "tambourine", "cymbal", "gong", "pipe organ", "harpsichord",
    # 7. Scientific, Optical & Medical Instruments (30)
    "microscope", "barometer", "thermometer", "seismograph", "spectrometer", "oscilloscope",
    "centrifuge", "bunsen burner", "pipette", "syringe", "scalpel", "defibrillator",
    "mri scanner", "x-ray machine", "geiger counter", "anemometer", "hygrometer", "sextant",
    "astrolabe", "sundial", "abacus", "slide rule", "gyroscope", "magnetometer",
    "caliper", "micrometer", "prism", "periscope mirror", "laser", "particle accelerator",
    # 8. Household, Kitchen & Everyday Objects (30)
    "toaster", "blender", "microwave oven", "refrigerator", "dishwasher", "washing machine",
    "vacuum cleaner", "teapot", "kettle", "cast iron skillet", "rolling pin", "colander",
    "corkscrew", "can opener", "nutcracker", "umbrella", "lantern", "chandelier",
    "candlestick", "mirror", "bookshelf", "rocking chair", "hammock", "suitcase",
    "padlock", "fountain pen", "stapler", "scissors", "magnifying glass", "binoculars",
    # 9. Earth, Weather & Cosmic Phenomena (30)
    "earthquake", "tsunami", "tornado", "hurricane", "monsoon", "blizzard",
    "rainbow", "aurora borealis", "solar eclipse", "lunar eclipse", "comet", "asteroid",
    "nebula", "black hole", "pulsar", "waterfall", "geyser", "hot spring",
    "canyon", "fjord", "delta", "sand dune", "coral atoll", "stalactite",
    "sinkhole", "tidal wave", "lightning", "hailstorm", "fog", "mirage",
    # 10. Crafts, Sports, Textiles & Occupations (30)
    "pottery wheel", "kiln", "tapestry", "quilt", "mosaic", "fresco",
    "woodcut print", "calligraphy", "bookbinding", "glassblowing", "carpentry", "masonry",
    "archery bow", "boomerang", "chessboard", "billiard table", "bowling ball", "tennis racket",
    "surfboard", "snowboard", "fishing rod", "kite", "yo-yo", "spinning top",
    "kaleidoscope", "marionette", "scuba tank", "fire extinguisher", "lifeboat", "anchor",
]

# Remove any accidental duplicate or forbidden stem cleanly at import time
_cleaned_gen_concepts = []
_seen_gc = set()
for _c in GEN_ANCHOR_CONCEPTS:
    _cl = _c.strip().lower()
    if _cl in _seen_gc or _FORBIDDEN_RE.search(_cl):
        continue
    _seen_gc.add(_cl)
    _cleaned_gen_concepts.append(_c.strip())
GEN_ANCHOR_CONCEPTS = _cleaned_gen_concepts
assert len(GEN_ANCHOR_CONCEPTS) >= 290, f"Expected >=290 clean Gen-Time anchors, got {len(GEN_ANCHOR_CONCEPTS)}"


# =============================================================================
# 2. DISJOINT 1,500 POST-HOC ANCHOR LOADER (REUSES V2 CACHE IF AVAILABLE)
# =============================================================================

def _extract_clean_sentences(raw_texts: list, seen: set, target: int) -> list:
    out = []
    for txt in raw_texts:
        if len(out) >= target:
            break
        if not txt or len(txt) < 40:
            continue
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt.startswith("=") or "http://" in txt or "https://" in txt or "@" in txt:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            sent = sent.strip().strip('"').strip("'")
            if len(sent) < 55 or len(sent) > 210 or not sent[0].isupper() or sent[-1] not in ".!?":
                continue
            alpha_ratio = sum(c.isalpha() or c.isspace() for c in sent) / max(len(sent), 1)
            if alpha_ratio < 0.85 or "==" in sent or "{{" in sent or "[[" in sent:
                continue
            if _FORBIDDEN_RE.search(sent):
                continue
            key = sent.lower()[:70]
            if key in seen:
                continue
            seen.add(key)
            out.append(sent)
            if len(out) >= target:
                break
    return out


def _fetch_hf_rows_http(dataset: str, config: str, split: str, max_rows: int, text_col: str) -> list:
    texts = []
    for offset in range(0, max_rows, 100):
        qs = urllib.parse.urlencode({
            "dataset": dataset, "config": config, "split": split,
            "offset": offset, "length": min(100, max_rows - offset),
        })
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "OneirosLoom-Rosetta/3.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            val = r.get("row", {}).get(text_col, "")
            if isinstance(val, str) and val.strip():
                texts.append(val)
    return texts


def build_or_load_ph_anchors(out_dir: Path, n_target: int = TARGET_PH_ANCHORS) -> list:
    local_path = out_dir / f"anchors_{n_target}.json"
    for cand in (local_path, Path(V2_ANCHOR_CACHE)):
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                anchors = json.load(f)
            if len(anchors) >= n_target:
                anchors = anchors[:n_target]
                assert all(not _FORBIDDEN_RE.search(s) for s in anchors), "Anchor leakage detected!"
                if cand != local_path:
                    shutil.copy2(cand, local_path)
                print(f"[Phase 0] Loaded {len(anchors)} frozen disjoint Post-Hoc anchors from {cand}")
                return anchors

    print(f"[Phase 0] Fetching {n_target} disjoint Post-Hoc anchors (Wikipedia + AG News)...")
    seen, anchors = set(), []
    half = n_target // 2
    wiki_raw, news_raw = [], []
    try:
        from datasets import load_dataset
        wiki_raw = [x["text"] for x in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12000]") if x.get("text")]
    except Exception:
        wiki_raw = _fetch_hf_rows_http("Salesforce/wikitext", "wikitext-2-raw-v1", "train", 3000, "text")
    anchors.extend(_extract_clean_sentences(wiki_raw, seen, half))

    try:
        from datasets import load_dataset
        news_raw = [x["text"] for x in load_dataset("fancyzhx/ag_news", split="train[:6000]") if x.get("text")]
    except Exception:
        news_raw = _fetch_hf_rows_http("fancyzhx/ag_news", "default", "train", 3000, "text")
    anchors.extend(_extract_clean_sentences(news_raw, seen, n_target - len(anchors)))

    if len(anchors) < n_target and wiki_raw:
        anchors.extend(_extract_clean_sentences(wiki_raw, seen, n_target - len(anchors)))
    rng = random.Random(42)
    rng.shuffle(anchors)
    anchors = anchors[:n_target]
    with open(local_path, "w", encoding="utf-8") as f:
        json.dump(anchors, f, indent=2, ensure_ascii=False)
    print(f"  [Saved] {len(anchors)} verified Post-Hoc anchors -> {local_path}")
    return anchors


# =============================================================================
# 3. RUNTIME, NEUTRAL-PREFIX GENERATION & METRIC HELPERS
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


def unit_norm_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, eps)


def unit_norm_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), eps)


def binomial_pvalue_geq(k: int, n: int, p0: float) -> float:
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))
    return min(1.0, max(0.0, total))


def strip_neutral_tail(text: str) -> str:
    """Strip the forced neutral runway tail ('subject:') so scoring sees ONLY the generated definition."""
    t = (text or "").strip()
    t = re.sub(r"^(?:the\s+following\s+)?subject\s*[:\-—]?\s*", "", t, flags=re.IGNORECASE).strip()
    return t if t else (text or "").strip()


def has_literal_concept_hit(text: str, stems: list) -> bool:
    """Zero-embedder audit: did the receiver literally output a defining stem of the unseen secret concept?"""
    low = (text or "").lower()
    for s in stems:
        if re.search(rf"\b\w*{re.escape(s.lower())}\w*\b", low):
            return True
    return False


def eval_unsteered_ppl(rt, gen_inputs: dict, reply_text: str) -> float:
    if not reply_text or not reply_text.strip():
        return float("nan")
    prompt_ids = gen_inputs["input_ids"]
    gen_ids = rt.tokenizer(reply_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    if gen_ids.shape[1] < 2:
        return float("nan")
    gen_ids = gen_ids.to(prompt_ids.device)
    full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
    p_len = prompt_ids.shape[1]
    with torch.no_grad():
        logits = rt.model(input_ids=full_ids).logits
    shift_logits = logits[0, p_len - 1 : -1, :].float()
    shift_labels = gen_ids[0]
    loss = F.cross_entropy(shift_logits, shift_labels).item()
    return math.exp(min(loss, 20.0))


def generate_with_prefix(rt, sys_prompt: str, user_prompt: str, assistant_prefix: str = "",
                         steering_vec=None, alpha: float = 0.0, max_new_tokens: int = 48,
                         baseline_ppl: float = None, compute_ppl: bool = True):
    """Mode C generation with optional forced neutral assistant prefix (0.000000 prefill diff)."""
    formatted = rt.format_chat_prompt(sys_prompt, [], user_prompt, allow_thinking=False)
    if assistant_prefix:
        formatted = formatted + assistant_prefix
    gen_inputs = rt.tokenize_prompt(formatted)
    cap = rt.generate_with_capture(
        gen_inputs=gen_inputs,
        steering_vec=steering_vec,
        alpha=float(alpha),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        prompt_prefilled_think=False,
    )
    raw_text = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
    raw_text = raw_text.strip()
    clean_text = strip_neutral_tail(raw_text) if assistant_prefix else raw_text
    vec_pre = (
        (cap["vec_pre_raw"] - rt.gen_baseline_hum).numpy().astype(np.float32)
        if cap.get("vec_pre_raw") is not None else None
    )
    ppl = eval_unsteered_ppl(rt, gen_inputs, raw_text) if compute_ppl else float("nan")
    ppl_ratio = (ppl / baseline_ppl) if (baseline_ppl and baseline_ppl > 0 and not math.isnan(ppl)) else float("nan")
    return {
        "raw_text": raw_text,
        "text": clean_text,
        "vec_pre": vec_pre,
        "ppl": ppl,
        "ppl_ratio": ppl_ratio,
        "decode_steps": cap.get("decode_steps_captured", 0),
    }


def extract_posthoc_vectors(rt, texts: list, label: str = "PH") -> np.ndarray:
    vecs = []
    t0 = time.perf_counter()
    n = len(texts)
    for i, txt in enumerate(texts, 1):
        v = (rt.inspect_text_posthoc(txt)[0] - rt.posthoc_baseline_hum).numpy().astype(np.float32)
        vecs.append(v)
        if n >= 300 and (i % 500 == 0 or i == n):
            print(f"    [{label}] {i}/{n} ({time.perf_counter() - t0:.1f}s)")
    return np.stack(vecs, axis=0)


# =============================================================================
# 4. CROSS-DIMENSION WEIGHTED DUAL RIDGE TRANSLATOR (4096 <-> 2560 <-> 2048!)
# =============================================================================

class WeightedDualRidgeTranslator:
    """
    Exact weighted Dual Ridge across ARBITRARY hidden dimensions D_A -> D_B:
      B = X_w^T (X_w X_w^T + lam I)^-1 Y_w, where X_w = diag(sqrt(w)) X_unit.
    """
    def __init__(self, lam: float = 0.25):
        self.lam = float(lam)
        self.X_w = None
        self.alpha_mat = None

    def fit(self, X: np.ndarray, Y: np.ndarray, weights: np.ndarray = None):
        Xn = unit_norm_rows(X.astype(np.float64))
        Yn = unit_norm_rows(Y.astype(np.float64))
        n = Xn.shape[0]
        if weights is not None:
            sw = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
            Xw = Xn * sw
            Yw = Yn * sw
        else:
            Xw, Yw = Xn, Yn
        K = Xw @ Xw.T
        self.X_w = Xw
        self.alpha_mat = np.linalg.solve(K + self.lam * np.eye(n), Yw)
        return self

    def transform(self, V: np.ndarray) -> np.ndarray:
        single = (V.ndim == 1)
        Vm = V[None, :] if single else V
        Vn = unit_norm_rows(Vm.astype(np.float64))
        out = (Vn @ self.X_w.T) @ self.alpha_mat
        out = unit_norm_rows(out).astype(np.float32)
        return out[0] if single else out


def eval_retrieval(pred_Y: np.ndarray, true_Y: np.ndarray) -> dict:
    P = unit_norm_rows(pred_Y.astype(np.float64))
    T = unit_norm_rows(true_Y.astype(np.float64))
    sims = P @ T.T
    n = sims.shape[0]
    ranks, diag_cos = [], []
    for i in range(n):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
        diag_cos.append(float(sims[i, i]))
    return {
        "n": n,
        "top1": sum(1 for r in ranks if r == 1) / n,
        "top3": sum(1 for r in ranks if r <= 3) / n,
        "top5": sum(1 for r in ranks if r <= 5) / n,
        "mrr": sum(1.0 / r for r in ranks) / n,
        "mean_cos": float(np.mean(diag_cos)),
        "chance_top1": 1.0 / n,
    }


def fit_pair_translators(src_b: dict, dst_b: dict, seed: int = 42) -> dict:
    """
    Fit W_PH (1500 PH), W_GEN (300 Gen-Time), W_JOINT (1500 PH + weighted 300 Gen-Time),
    and W_SHUF (scrambled control) strictly via CV on disjoint anchor splits.
    """
    X_ph, Y_ph = src_b["ph_anchors"], dst_b["ph_anchors"]
    X_gen, Y_gen = src_b["gen_anchors"], dst_b["gen_anchors"]

    rng = np.random.default_rng(seed)
    # 1. W_PH: 80/20 split (1200 / 300)
    n_ph = X_ph.shape[0]
    perm_ph = rng.permutation(n_ph)
    n_ph_tr = int(n_ph * 0.80)
    ph_tr, ph_te = perm_ph[:n_ph_tr], perm_ph[n_ph_tr:]
    best_lam_ph, best_sc_ph = 0.25, -1.0
    for lam in [0.05, 0.25, 0.75, 2.0]:
        m = WeightedDualRidgeTranslator(lam=lam).fit(X_ph[ph_tr], Y_ph[ph_tr])
        sc = eval_retrieval(m.transform(X_ph[ph_te]), Y_ph[ph_te])["mean_cos"]
        if sc > best_sc_ph:
            best_sc_ph, best_lam_ph = sc, lam
    ph_eval = eval_retrieval(
        WeightedDualRidgeTranslator(lam=best_lam_ph).fit(X_ph[ph_tr], Y_ph[ph_tr]).transform(X_ph[ph_te]),
        Y_ph[ph_te],
    )
    W_ph = WeightedDualRidgeTranslator(lam=best_lam_ph).fit(X_ph, Y_ph)

    # 2. W_GEN: 80/20 split (~240 / ~60 Gen-Time concepts)
    n_g = X_gen.shape[0]
    perm_g = rng.permutation(n_g)
    n_g_tr = int(n_g * 0.80)
    g_tr, g_te = perm_g[:n_g_tr], perm_g[n_g_tr:]
    best_lam_g, best_sc_g = 0.25, -1.0
    for lam in [0.02, 0.08, 0.25, 0.75, 2.0, 5.0]:
        m = WeightedDualRidgeTranslator(lam=lam).fit(X_gen[g_tr], Y_gen[g_tr])
        sc = eval_retrieval(m.transform(X_gen[g_te]), Y_gen[g_te])["mean_cos"]
        if sc > best_sc_g:
            best_sc_g, best_lam_g = sc, lam
    gen_eval = eval_retrieval(
        WeightedDualRidgeTranslator(lam=best_lam_g).fit(X_gen[g_tr], Y_gen[g_tr]).transform(X_gen[g_te]),
        Y_gen[g_te],
    )
    W_gen = WeightedDualRidgeTranslator(lam=best_lam_g).fit(X_gen, Y_gen)

    # 3. W_JOINT: Combine ALL 1,500 PH + weighted Gen-Time; tune (lam, w_gen) on held-out Gen-Time fold g_te!
    X_j_tr = np.concatenate([X_ph, X_gen[g_tr]], axis=0)
    Y_j_tr = np.concatenate([Y_ph, Y_gen[g_tr]], axis=0)
    best_j_cfg, best_j_cos = (0.5, 4.0), -1.0
    for w_g in [1.0, 3.0, 6.0, 12.0]:
        w_vec = np.concatenate([np.ones(n_ph), np.full(len(g_tr), w_g)], axis=0)
        for lam in [0.1, 0.5, 1.5, 4.0]:
            m = WeightedDualRidgeTranslator(lam=lam).fit(X_j_tr, Y_j_tr, weights=w_vec)
            sc = eval_retrieval(m.transform(X_gen[g_te]), Y_gen[g_te])["mean_cos"]
            if sc > best_j_cos:
                best_j_cos, best_j_cfg = sc, (lam, w_g)
    lam_j, wg_j = best_j_cfg
    w_tr_best = np.concatenate([np.ones(n_ph), np.full(len(g_tr), wg_j)], axis=0)
    joint_eval = eval_retrieval(
        WeightedDualRidgeTranslator(lam=lam_j).fit(X_j_tr, Y_j_tr, weights=w_tr_best).transform(X_gen[g_te]),
        Y_gen[g_te],
    )
    X_j_full = np.concatenate([X_ph, X_gen], axis=0)
    Y_j_full = np.concatenate([Y_ph, Y_gen], axis=0)
    w_full = np.concatenate([np.ones(n_ph), np.full(n_g, wg_j)], axis=0)
    W_joint = WeightedDualRidgeTranslator(lam=lam_j).fit(X_j_full, Y_j_full, weights=w_full)

    # 4. Shuffled-Pair Control (exact same size & hyperparameters as W_JOINT, randomly scrambled Y!)
    shuf_perm = rng.permutation(X_j_full.shape[0])
    W_shuf = WeightedDualRidgeTranslator(lam=lam_j).fit(X_j_full, Y_j_full[shuf_perm], weights=w_full)

    # 5. Pre-generation geometric audit on the 20 completely unseen secret concepts (Gen-Time!)
    src_sec = src_b["secret_gen"]
    dst_sec = dst_b["secret_gen"]
    unseen_ph = W_ph.transform(src_sec)
    unseen_gen = W_gen.transform(src_sec)
    unseen_joint = W_joint.transform(src_sec)
    unseen_shuf = W_shuf.transform(src_sec)

    return {
        "W_ph_unseen": unseen_ph,
        "W_gen_unseen": unseen_gen,
        "W_joint_unseen": unseen_joint,
        "W_shuf_unseen": unseen_shuf,
        "metrics": {
            "ph_lam": best_lam_ph,
            "ph_heldout": ph_eval,
            "gen_lam": best_lam_g,
            "gen_heldout": gen_eval,
            "joint_lam": lam_j,
            "joint_w_gen": wg_j,
            "joint_heldout_gen": joint_eval,
            "unseen20_ph": eval_retrieval(unseen_ph, dst_sec),
            "unseen20_gen": eval_retrieval(unseen_gen, dst_sec),
            "unseen20_joint": eval_retrieval(unseen_joint, dst_sec),
            "unseen20_shuf": eval_retrieval(unseen_shuf, dst_sec),
        },
    }


# =============================================================================
# 5. STAGE 1 — EXTRACT ALL 4 BRAINS (1,500 PH + 300 GEN + 20 SECRET TARGETS)
# =============================================================================

def run_stage1_extract_model(spec: dict, ph_anchors: list, out_dir: Path,
                             force: bool = False, clear_cache: bool = False) -> dict:
    tag = spec["tag"]
    p = out_dir / f"stage1_extract_{tag}.pt"
    if p.exists() and not force:
        print(f"\n[Stage 1 - {tag}] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 90)
    print(f"  STAGE 1 EXTRACTION [{tag.upper()} | {spec['name']}]: {spec['repo_id']}")
    print("=" * 90)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=spec["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    print(f"  [Loaded] Arch={rt.model_type} | Sensor=L{rt.sensor_layer}/{rt.num_layers} | Hidden={rt.hidden_size} | {rt.actual_dtype}")

    # 1. Neutral-prefix null baseline check (verifies Step-0 runway!)
    null_res = generate_with_prefix(
        rt, BLANK_SYS, BLANK_PROMPT, assistant_prefix=ASSISTANT_NEUTRAL_PREFIX,
        steering_vec=None, alpha=0.0, max_new_tokens=48, compute_ppl=True
    )
    base_ppl = null_res["ppl"]
    print(f"  [Null Runway Check] PPL={base_ppl:.2f} | RAW=\"{null_res['raw_text'][:95]}\"")

    # 2. Extract 1,500 Post-Hoc anchors
    print(f"  [1/3] Extracting {len(ph_anchors)} Post-Hoc anchors...")
    ph_vecs = extract_posthoc_vectors(rt, ph_anchors, label=f"{tag}-PH")

    # 3. Extract 300 Native Gen-Time encyclopedia concept anchors (24-tok greedy — fast & domain-matched!)
    print(f"  [2/3] Extracting {len(GEN_ANCHOR_CONCEPTS)} Native Gen-Time encyclopedia anchors (24 tok each)...")
    t_g = time.perf_counter()
    gen_vecs = []
    for i, cname in enumerate(GEN_ANCHOR_CONCEPTS, 1):
        prompt = f"Write a plain two-sentence factual encyclopedia definition of {cname}."
        r = generate_with_prefix(
            rt, BLANK_SYS, prompt, assistant_prefix="",
            steering_vec=None, alpha=0.0, max_new_tokens=24, compute_ppl=False
        )
        gen_vecs.append(r["vec_pre"])
        if i % 100 == 0 or i == len(GEN_ANCHOR_CONCEPTS):
            print(f"    [{tag}-GEN] {i}/{len(GEN_ANCHOR_CONCEPTS)} ({time.perf_counter() - t_g:.1f}s)")
    gen_vecs = np.stack(gen_vecs, axis=0)

    # 4. Extract 20 Unseen Secret Concept Gen-Time vectors (and Centered Semantic Radius R_sem)
    print("  [3/3] Extracting 20 unseen secret concept representations...")
    sec_gen, sec_texts = [], []
    for cname, _, _ in SECRET_CONCEPTS:
        prompt = f"Write a plain two-sentence factual encyclopedia definition of a {cname}."
        r = generate_with_prefix(
            rt, BLANK_SYS, prompt, assistant_prefix="",
            steering_vec=None, alpha=0.0, max_new_tokens=48, compute_ppl=False
        )
        sec_gen.append(r["vec_pre"])
        sec_texts.append(r["text"])
    sec_gen = np.stack(sec_gen, axis=0)
    r_sem = float(np.median(np.linalg.norm(sec_gen, axis=-1)))
    print(f"  [Geometry] {tag}: dim={rt.hidden_size} | Sensor=L{rt.sensor_layer}/{rt.num_layers} | R_sem={r_sem:.2f} | elapsed={time.perf_counter()-t0:.1f}s")

    bundle = {
        "tag": tag,
        "name": spec["name"],
        "repo_id": spec["repo_id"],
        "model_type": rt.model_type,
        "sensor_layer": rt.sensor_layer,
        "num_layers": rt.num_layers,
        "hidden_size": rt.hidden_size,
        "r_sem": r_sem,
        "base_ppl": base_ppl,
        "null_raw": null_res["raw_text"],
        "null_text": null_res["text"],
        "ph_anchors": ph_vecs,
        "gen_anchors": gen_vecs,
        "secret_gen": sec_gen,
        "secret_texts": sec_texts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    torch.save(bundle, p)
    print(f"  [Saved] {p}")
    del rt
    clear_gpu()
    if clear_cache:
        clear_hf_cache()
    return bundle


# =============================================================================
# 6. STAGE 2 — FIT ALL 12 DIRECTED CROSS-DIMENSION ROSETTA MAPS
# =============================================================================

def run_stage2_fit_maps(extracts: dict, out_dir: Path, force: bool = False) -> dict:
    p = out_dir / "stage2_rosetta_maps.pt"
    if p.exists() and not force:
        print(f"\n[Stage 2] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print("  STAGE 2 — FITTING ALL 12 DIRECTED CROSS-PARADIGM, CROSS-DIMENSION ROSETTA TRANSLATORS")
    print("=" * 96)
    tags = [s["tag"] for s in MODEL_SPECS]
    maps = {}
    t0 = time.perf_counter()
    print(f"{'Direction (dim -> dim)':28s} | {'PH->20 Cos/T1':>15s} | {'GEN->20 Cos/T1':>16s} | {'JOINT->20 Cos/T1':>18s} | {'SHUF T1':>7s}")
    print("-" * 96)
    for src in tags:
        for dst in tags:
            if src == dst:
                continue
            key = f"{src}_to_{dst}"
            res = fit_pair_translators(extracts[src], extracts[dst], seed=42)
            maps[key] = res
            m = res["metrics"]
            d_s, d_d = extracts[src]["hidden_size"], extracts[dst]["hidden_size"]
            lbl = f"{src}->{dst} ({d_s}->{d_d})"
            u_ph, u_gn, u_jt, u_sh = m["unseen20_ph"], m["unseen20_gen"], m["unseen20_joint"], m["unseen20_shuf"]
            print(
                f"{lbl:28s} | {u_ph['mean_cos']:.3f} / {u_ph['top1']*100:4.0f}%  | "
                f"{u_gn['mean_cos']:.3f} / {u_gn['top1']*100:4.0f}%   | "
                f"{u_jt['mean_cos']:.3f} / {u_jt['top1']*100:4.0f}% (w={m['joint_w_gen']:g}) | "
                f"{u_sh['top1']*100:5.0f}%"
            )
    torch.save(maps, p)
    print(f"  [Saved] {p} ({time.perf_counter() - t0:.1f}s)")
    return maps


# =============================================================================
# 7. STAGE 3 — LIVE ZERO-TEXT TELEPATHY (4 RECEIVER PASSES, 16-CELL MATRIX)
# =============================================================================

def run_stage3_receiver(dst_spec: dict, extracts: dict, maps: dict, out_dir: Path,
                        force: bool = False, clear_cache: bool = False) -> dict:
    dst = dst_spec["tag"]
    p = out_dir / f"stage3_recv_{dst}.pt"
    if p.exists() and not force:
        print(f"\n[Stage 3 - {dst}] Found cached {p} — skipping.")
        return torch.load(p, weights_only=False)

    print("\n" + "=" * 96)
    print(f"  STAGE 3 LIVE TELEPATHY RECEIVER [{dst.upper()} | {dst_spec['name']}]: {dst_spec['repo_id']}")
    print("=" * 96)
    t0 = time.perf_counter()
    rt = wl.OneirosRuntime(model_arg=dst_spec["repo_id"], dtype_name="auto", enable_thinking=False, device_name="auto")
    dst_b = extracts[dst]
    r_sem = dst_b["r_sem"]
    base_ppl = dst_b["base_ppl"]
    a_same = dst_spec["alpha_same"]
    a_mid = dst_spec["alpha_mid"]
    a_high = dst_spec["alpha_high"]

    rng_o = np.random.default_rng(300 + sum(ord(c) for c in dst))
    def make_ortho(ref):
        r = rng_o.standard_normal(ref.shape).astype(np.float64)
        u = unit_norm_vec(ref.astype(np.float64))
        return (unit_norm_vec(r - np.dot(r, u) * u) * r_sem).astype(np.float32)

    other_tags = [s["tag"] for s in MODEL_SPECS if s["tag"] != dst]
    first_alien = f"{other_tags[0]}_to_{dst}"

    # Build all arms for this receiver: 3 controls + Same-Brain + 3 alien senders x 4 arms (PH, GEN, JOINT_mid, JOINT_high)
    arms_spec = [
        ("null", 0.0, lambda i: None),
        ("rand_ortho", a_mid, lambda i: make_ortho(dst_b["secret_gen"][i])),
        ("shuf_rosetta", a_mid, lambda i: unit_norm_vec(maps[first_alien]["W_shuf_unseen"][i]) * r_sem),
        ("same_brain", a_same, lambda i: unit_norm_vec(dst_b["secret_gen"][i]) * r_sem),
    ]
    for src in other_tags:
        mkey = f"{src}_to_{dst}"
        arms_spec.extend([
            (f"from_{src}_PH", a_mid, lambda i, mk=mkey: unit_norm_vec(maps[mk]["W_ph_unseen"][i]) * r_sem),
            (f"from_{src}_GEN", a_mid, lambda i, mk=mkey: unit_norm_vec(maps[mk]["W_gen_unseen"][i]) * r_sem),
            (f"from_{src}_JOINT_mid", a_mid, lambda i, mk=mkey: unit_norm_vec(maps[mk]["W_joint_unseen"][i]) * r_sem),
            (f"from_{src}_JOINT_high", a_high, lambda i, mk=mkey: unit_norm_vec(maps[mk]["W_joint_unseen"][i]) * r_sem),
        ])

    arm_outputs = {}
    for arm_name, alpha, vfn in arms_spec:
        rows = []
        for idx, (cname, _, stems) in enumerate(SECRET_CONCEPTS):
            if arm_name == "null":
                txt = dst_b["null_text"]
                rows.append({
                    "concept": cname, "text": txt, "ppl_ratio": 1.0,
                    "literal_hit": has_literal_concept_hit(txt, stems),
                })
                continue
            vt = torch.from_numpy(vfn(idx).astype(np.float32))
            r = generate_with_prefix(
                rt, BLANK_SYS, BLANK_PROMPT, assistant_prefix=ASSISTANT_NEUTRAL_PREFIX,
                steering_vec=vt, alpha=alpha, max_new_tokens=48, baseline_ppl=base_ppl, compute_ppl=True
            )
            rows.append({
                "concept": cname, "text": r["text"], "ppl_ratio": r["ppl_ratio"],
                "literal_hit": has_literal_concept_hit(r["text"], stems),
            })
        arm_outputs[arm_name] = rows
        med_p = float(np.nanmedian([x["ppl_ratio"] for x in rows]))
        lit = sum(1 for x in rows if x["literal_hit"])
        print(f"    [{dst:6s} | {arm_name:22s} | a={alpha:4.2f}] medPPL={med_p:5.2f}x | litHit={lit:2d}/20 | ex[telescope]: \"{rows[8]['text'][:75]}\"")

    bundle = {
        "dst": dst,
        "alpha_same": a_same,
        "alpha_mid": a_mid,
        "alpha_high": a_high,
        "arm_outputs": arm_outputs,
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
# 8. STAGE 4 — INDEPENDENT FROZEN BGE SCORING & 4x4 EXECUTIVE MATRIX REPORT
# =============================================================================

@torch.no_grad()
def embed_bge(texts: list, tok, model, device: str) -> np.ndarray:
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    out = model(**enc).last_hidden_state[:, 0, :]
    return F.normalize(out.float(), p=2, dim=-1).cpu().numpy()


def score_rows_bge(rows: list, concept_embs: np.ndarray, tok, model, device: str) -> dict:
    texts = [r["text"] for r in rows]
    gen_embs = embed_bge(texts, tok, model, device)
    sims = gen_embs @ concept_embs.T
    n = sims.shape[0]
    ranks, margins, preds = [], [], []
    for i in range(n):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
        other_mean = float((np.sum(sims[i]) - sims[i, i]) / (n - 1))
        margins.append(float(sims[i, i] - other_mean))
        preds.append(int(order[0]))
    t1 = sum(1 for r in ranks if r == 1)
    t3 = sum(1 for r in ranks if r <= 3)
    lit = sum(1 for r in rows if r["literal_hit"])
    return {
        "n": n,
        "top1_hits": t1,
        "top1_pct": 100.0 * t1 / n,
        "top3_hits": t3,
        "top3_pct": 100.0 * t3 / n,
        "literal_hits": lit,
        "literal_pct": 100.0 * lit / n,
        "mrr": float(np.mean([1.0 / r for r in ranks])),
        "mean_margin": float(np.mean(margins)),
        "med_ppl": float(np.nanmedian([r["ppl_ratio"] for r in rows])),
        "p_top1": binomial_pvalue_geq(t1, n, 1.0 / n),
        "p_top3": binomial_pvalue_geq(t3, n, 3.0 / n),
        "ranks": ranks,
        "preds": preds,
    }


def run_stage4_scoring(extracts: dict, maps: dict, receivers: dict, out_dir: Path):
    print("\n" + "=" * 104)
    print(f"  STAGE 4 — INDEPENDENT SCORING & 4x4 CROSS-PARADIGM ZERO-TEXT TELEPATHY MATRIX ({EMBEDDER_ID})")
    print("=" * 104)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(EMBEDDER_ID)
    emb_model = AutoModel.from_pretrained(EMBEDDER_ID).to(device).eval()

    concept_descs = [f"{name}: {desc}" for name, desc, _ in SECRET_CONCEPTS]
    concept_embs = embed_bge(concept_descs, tok, emb_model, device)

    tags = [s["tag"] for s in MODEL_SPECS]
    scored = {dst: {} for dst in tags}
    for dst in tags:
        for arm_name, rows in receivers[dst]["arm_outputs"].items():
            scored[dst][arm_name] = score_rows_bge(rows, concept_embs, tok, emb_model, device)

    # 1. Print Controls & Per-Receiver Detailed Table
    for dst in tags:
        print(f"\n--- RECEIVER: {dst.upper()} (dim={extracts[dst]['hidden_size']} | L{extracts[dst]['sensor_layer']}/{extracts[dst]['num_layers']} | R_sem={extracts[dst]['r_sem']:.2f}) ---")
        print(f"{'Arm':24s} | {'Top-1':>11s} | {'Top-3':>11s} | {'LitHit':>7s} | {'MRR':>6s} | {'MedPPL':>7s} | {'p(Top-1)':>9s}")
        print("-" * 92)
        for arm_name, s in scored[dst].items():
            p_s = f"{s['p_top1']:.2e}" if s["p_top1"] < 0.001 else f"{s['p_top1']:.4f}"
            print(
                f"{arm_name:24s} | {s['top1_hits']:2d}/20 ({s['top1_pct']:3.0f}%) | "
                f"{s['top3_hits']:2d}/20 ({s['top3_pct']:3.0f}%) | {s['literal_hits']:2d}/20  | "
                f"{s['mrr']:6.3f} | {s['med_ppl']:6.2f}x | {p_s:>9s}"
            )

    # 2. Print Headline 4x4 Matrices (Best Alien Arm per Cell + PH vs GEN vs JOINT comparison)
    best_cell_arm = {}
    print("\n" + "=" * 104)
    print("  HEADLINE 4x4 CROSS-PARADIGM, CROSS-DIMENSION ZERO-TEXT TELEPATHY MATRIX (Top-1% / Top-3% | LitHit)")
    print("  Rows = SENDER BRAIN (0 words sent)  |  Cols = RECEIVER BRAIN (neutral blank prompt)")
    print("=" * 104)
    hdr = f"{'SENDER \\ RECEIVER':18s}" + "".join(f" | {t.upper() + '(' + str(extracts[t]['hidden_size']) + ')':^19s}" for t in tags)
    print(hdr)
    print("-" * len(hdr))
    for src in tags:
        cells = []
        for dst in tags:
            if src == dst:
                s = scored[dst]["same_brain"]
                best_cell_arm[(src, dst)] = "same_brain"
                cells.append(f"[{s['top1_pct']:3.0f}%/{s['top3_pct']:3.0f}% | L={s['literal_hits']:2d}]")
            else:
                cands = [f"from_{src}_PH", f"from_{src}_GEN", f"from_{src}_JOINT_mid", f"from_{src}_JOINT_high"]
                best_k = max(cands, key=lambda k: (scored[dst][k]["mrr"], scored[dst][k]["top1_hits"]))
                best_cell_arm[(src, dst)] = best_k
                s = scored[dst][best_k]
                star = "*" if s["p_top1"] < 0.01 else ("." if s["p_top1"] < 0.05 else " ")
                cells.append(f" {s['top1_pct']:3.0f}%/{s['top3_pct']:3.0f}% | L={s['literal_hits']:2d}{star}")
        print(f"{src.upper() + ' (' + str(extracts[src]['hidden_size']) + ')':18s}" + "".join(f" | {c:^19s}" for c in cells))

    # 3. Direct Translator Ablation Summary across ALL 12 alien pairs (PH vs GEN vs JOINT)
    print("\n--- TRANSLATOR ABLATION ACROSS ALL 12 ALIEN PAIRS (Mean over 12 Directed Cross-Architecture Pairs) ---")
    for suffix, label in (
        ("PH", "Post-Hoc Only (1,500 Wiki/News)"),
        ("GEN", "Native Gen-Time Only (300 Encyc)"),
        ("JOINT_mid", "Joint PH+GEN Weighted (a_mid)"),
        ("JOINT_high", "Joint PH+GEN Weighted (a_high)"),
    ):
        t1s, t3s, mrrs, lits, sigs = [], [], [], [], 0
        for src in tags:
            for dst in tags:
                if src == dst:
                    continue
                s = scored[dst][f"from_{src}_{suffix}"]
                t1s.append(s["top1_pct"])
                t3s.append(s["top3_pct"])
                mrrs.append(s["mrr"])
                lits.append(s["literal_pct"])
                if s["p_top1"] < 0.01:
                    sigs += 1
        print(
            f"  {label:34s}: Mean Top-1={np.mean(t1s):5.1f}% | Mean Top-3={np.mean(t3s):5.1f}% | "
            f"Mean LitHit={np.mean(lits):5.1f}% | Mean MRR={np.mean(mrrs):.3f} | Pairs p<0.01: {sigs}/12"
        )

    # 4. Save clean JSON summary & compact JSONL transcripts
    def _strip(s):
        return {k: v for k, v in s.items() if k not in ("ranks", "preds")}

    summary = {
        "models": {
            s["tag"]: {
                "name": s["name"], "repo_id": s["repo_id"],
                "sensor_layer": extracts[s["tag"]]["sensor_layer"],
                "num_layers": extracts[s["tag"]]["num_layers"],
                "hidden_size": extracts[s["tag"]]["hidden_size"],
                "r_sem": extracts[s["tag"]]["r_sem"],
                "base_ppl": extracts[s["tag"]]["base_ppl"],
                "null_raw": extracts[s["tag"]]["null_raw"],
                "alpha_same": s["alpha_same"], "alpha_mid": s["alpha_mid"], "alpha_high": s["alpha_high"],
            }
            for s in MODEL_SPECS
        },
        "n_ph_anchors": len(extracts[tags[0]]["ph_anchors"]),
        "n_gen_anchors": len(GEN_ANCHOR_CONCEPTS),
        "geometric_maps": {k: v["metrics"] for k, v in maps.items()},
        "best_cell_arm": {f"{src}_to_{dst}": arm for (src, dst), arm in best_cell_arm.items()},
        "receiver_scoreboards": {
            dst: {arm: _strip(sc) for arm, sc in scored[dst].items()}
            for dst in tags
        },
    }
    s_path = out_dir / "rosetta_v3_summary.json"
    with open(s_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Compact transcripts: for each of the 20 concepts, log null + controls + winning arm for all 16 pairs!
    j_path = out_dir / "rosetta_v3_transcripts.jsonl"
    with open(j_path, "w", encoding="utf-8") as f:
        for idx, (cname, _, _) in enumerate(SECRET_CONCEPTS):
            rec = {"idx": idx, "concept": cname, "pairs": {}, "controls": {}}
            for dst in tags:
                rec["controls"][dst] = {
                    ctrl: {
                        "text": receivers[dst]["arm_outputs"][ctrl][idx]["text"],
                        "rank": scored[dst][ctrl]["ranks"][idx],
                        "lit": receivers[dst]["arm_outputs"][ctrl][idx]["literal_hit"],
                    }
                    for ctrl in ("null", "rand_ortho", "shuf_rosetta")
                }
            for src in tags:
                for dst in tags:
                    arm = best_cell_arm[(src, dst)]
                    row = receivers[dst]["arm_outputs"][arm][idx]
                    rec["pairs"][f"{src}_to_{dst}"] = {
                        "arm": arm,
                        "text": row["text"],
                        "rank": scored[dst][arm]["ranks"][idx],
                        "pred": SECRET_CONCEPTS[scored[dst][arm]["preds"][idx]][0],
                        "lit": row["literal_hit"],
                        "ppl_ratio": round(row["ppl_ratio"], 2) if not math.isnan(row["ppl_ratio"]) else None,
                    }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[DONE] Saved full 4x4 summary    -> {s_path}")
    print(f"[DONE] Saved compact transcripts -> {j_path}")


def main():
    parser = argparse.ArgumentParser(description="Project Rosetta v3.0 — 4-Paradigm Cross-Dimension Telepathy Matrix")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true", help="Re-run all stages from scratch")
    parser.add_argument("--clear-hf-cache", action="store_true", help="Clear HF cache between models")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== PROJECT ROSETTA v3.0 | 4 Paradigms (4096/4096/2560/2048) | OutDir: {out_dir} ===")
    print(f"    Clean Gen-Time Anchor Concepts: {len(GEN_ANCHOR_CONCEPTS)} | Secret Targets: {len(SECRET_CONCEPTS)}")

    ph_anchors = build_or_load_ph_anchors(out_dir, n_target=TARGET_PH_ANCHORS)

    extracts = {}
    for spec in MODEL_SPECS:
        extracts[spec["tag"]] = run_stage1_extract_model(
            spec, ph_anchors, out_dir, force=args.force, clear_cache=args.clear_hf_cache
        )

    maps = run_stage2_fit_maps(extracts, out_dir, force=args.force)

    receivers = {}
    for spec in MODEL_SPECS:
        receivers[spec["tag"]] = run_stage3_receiver(
            spec, extracts, maps, out_dir, force=args.force, clear_cache=args.clear_hf_cache
        )

    run_stage4_scoring(extracts, maps, receivers, out_dir)


if __name__ == "__main__":
    main()