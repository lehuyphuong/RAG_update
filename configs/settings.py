"""
Central configuration for slide-rag.
All tuneable parameters live here — never scattered in source files.

This is the "baseline" configuration: 1 slide = 1 chunk, with BOTH a text
named-vector (nomic-embed-text-v1.5) and an image named-vector (CLIP),
stored late-fusion style in Qdrant. No deduplication / merging is applied —
every slide from every deck becomes its own point. This is the reference
point against which the dedup pipeline (Buoc 1-5) will later be compared.
"""

from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

RAW_PPTX_DIR = DATA_DIR / "raw_pptx"          # downloaded .pptx files
RENDER_DIR = DATA_DIR / "rendered_slides"     # per-slide PNG renders (scratch)
RAW_PPTX_DIR.mkdir(exist_ok=True)
RENDER_DIR.mkdir(exist_ok=True)

# Dataset
# PPTAgent/Zenodo10K: ~10,448 real-world .pptx files crawled from Zenodo,
# CC-BY family licenses. https://huggingface.co/datasets/Forceless/Zenodo10K
DATASET_NAME = "Forceless/Zenodo10K"
DATASET_SPLIT = "pptx"

# None = all 10,448 files. Set an int for a capped run, e.g. 30.
MAX_DECKS: int | None = 30

# Skip files larger than this to keep a capped run fast and predictable
# (some Zenodo decks are >100MB with embedded video/large images).
MAX_PPTX_SIZE_MB = 30

# Rendering (pptx -> per-slide PNG via LibreOffice + PyMuPDF)
LIBREOFFICE_BIN = "libreoffice"     # must be on PATH
RENDER_DPI = 100                    # resolution for rasterizing slide PDF pages
LIBREOFFICE_TIMEOUT_S = 180         # per-deck conversion timeout

#  Chunking
# Baseline chunking strategy: 1 slide = 1 chunk (no RecursiveCharacter split).
# Each chunk carries both its extracted text and its rendered slide image.
MAX_TEXT_CHARS_PER_SLIDE = 2000   # safety cap; very text-heavy slides are truncated

# Embedding: text (nomic-embed-text-v1.5 via Ollama)
EMBED_MODEL = "nomic-embed-text"   # Ollama model tag
TEXT_EMBED_DIM = 768               # nomic-embed-text-v1.5 output dimension
OLLAMA_BASE_URL = "http://localhost:11434"

# Embedding: image (CLIP, local inference)
# ViT-B/32 chosen for the 4GB VRAM constraint (RTX 1050).
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
IMAGE_EMBED_DIM = 512              # CLIP ViT-B/32 output dimension
CLIP_DEVICE = "cuda"               # falls back to "cpu" automatically if unavailable

# Slides with no extractable text still get embedded (empty-string -> nomic
# still returns a vector); slides that fail to render fall back to a
# zero-vector for the "image" field (flagged via payload "has_image": false).

# Vector store
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "slides_baseline"

TEXT_VECTOR_NAME = "text"
IMAGE_VECTOR_NAME = "image"

# Batch sizes — tune down if RAM is tight
EMBED_BATCH_SIZE = 32     # slides sent to Ollama / CLIP per batch
UPSERT_BATCH_SIZE = 128   # points upserted to Qdrant per batch

# Deduplication: Step 1+2 gates (revised architecture)
# Architecture: gate2-primary + gate1-as-feature (see src/dedup/gates.py).
#
# NEW FLOW (based on empirical analysis of 1126 adjacent pairs, 50 decks):
#   1. Compute ALL signals (sha256, pHash, dHash, Jaccard, text/image cosine)
#      once per pair -- no signal is computed "only if" another passes first.
#   2. Gate 2 (semantic + visual cosine) is the PRIMARY filter:
#      pass => proceed to merge_type classification + Step 3.
#      fail => index chunk as-is (same as plain baseline).
#   3. Gate 1 signals (sha256 / pHash / Jaccard) are used as FEATURES to
#      classify merge_type -- they determine *how* to merge, not *whether*.
#
# Why gate2-primary? Empirical finding: with the old cascade (gate1 => gate2),
# 29/77 pairs (37.7%) that passed gate2 were blocked by gate1, because
# pHash Hamming distance has a broad continuous distribution (median=26/64)
# with no clean decision boundary. Gate2 (cosine on reused vectors, cost≈0)
# is a stronger and cheaper separator -- so it runs first.
#
# All numeric thresholds below are empirically motivated by the 50-deck run
# (see analysis in dedup_pairs_report.csv) but still require validation
# against ground-truth labeled pairs before being considered final.

# Gate 2: primary filter (semantic + visual cosine)
# Both thresholds must be met for a pair to become a candidate.
# If either side has no rendered image (CLIP fallback zero-vector),
# the image cosine is undefined and the gate falls back to text-only.
DEDUP_TEXT_COSINE_THRESHOLD = 0.85
DEDUP_IMAGE_COSINE_THRESHOLD = 0.85

# Gate 1 signals: thresholds used for merge_type classification
# These are no longer hard gates -- they classify HOW to merge, not WHETHER.
# Three merge_type values (assigned in priority order):
#   "exact_duplicate"      : sha256_exact=True (byte-identical text)
#                            => keep one copy, no merge needed
#   "structural_incremental": phash_low AND jaccard_high (layout + text similar)
#                            => diff-based merge (LCS)
#   "semantic_incremental" : only cosine high, phash/jaccard don't agree
#                            => NLI containment required (Step 3)
DEDUP_PHASH_HAMMING_THRESHOLD = 10    # "layout looks the same"
DEDUP_JACCARD_THRESHOLD = 0.40        # lowered from 0.7 (empirical: 0.7 was
                                       # too strict for paraphrased text;
                                       # 0.4 captures partial-overlap cases
                                       # while excluding template-only overlap)

# Shingle size (used by both Gate 2 path and merge_type classifier)
DEDUP_SHINGLE_SIZE = 3            # word n-gram size (unchanged)

# Per-run CSV report (overwritten each run).
DEDUP_REPORT_PATH = DATA_DIR / "dedup_pairs_report.csv"

# Deduplication: Step 3 — containment check
# Step 3 determines DIRECTION of containment for gate2-passing candidate pairs.
# It runs AFTER merge_type classification (Step 1 signals) and produces:
#   containment_direction : "a_in_b" | "b_in_a" | "overlap" | "visual_only"
#   containment_confidence: float 0-1 (how certain the direction is)
#
# Three tiers matching merge_type (easy => hard):
#
# Tier 1 — exact_duplicate: direction = "a_equals_b", confidence = 1.0
#   No computation needed. sha256_exact already proves byte-identical text.
#
# Tier 2 — structural_incremental: LCS/diff at sentence level (no NLI model).
#   Split text into sentences, compute LCS, count unique units on each side.
#   r_a2b = coverage of A's sentences by B (how much of A is in B)
#   r_b2a = coverage of B's sentences by A (how much of B is in A)
#   direction is inferred from which side has more "uncovered" sentences.
#   Threshold: if coverage ratio diff >= DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF,
#   direction is clear; otherwise "overlap".
#
# Tier 3 — semantic_incremental: NLI entailment at sentence level.
#   For each sentence s_a in A, find the max NLI entailment score against
#   all sentences in B ("B entails s_a" = B contains the info of s_a).
#   r_a2b = fraction of A sentences "covered" by B (score >= NLI threshold).
#   r_b2a = fraction of B sentences "covered" by A.
#   Same direction logic as Tier 2.
#   Sub-case both_text_empty: skip NLI, use image_cosine alone (direction
#   is always "visual_only" -- no text to establish containment direction).
#
# NLI model: DeBERTa-v3-large fine-tuned on MNLI+FEVER+ANLI+ling-wanli.
# Chosen for strong zero-shot NLI performance without requiring GPU at
# ingest time (runs on CPU in ~200ms/pair at sentence level).
# HF model id: "cross-encoder/nli-deberta-v3-large"
# Lazy-loaded on first use (only when semantic_incremental pairs exist).

# Tier 2 (structural): LCS coverage threshold
# If |r_a2b - r_b2a| >= this value, direction is considered clear.
# Below this => "overlap" (both sides contribute unique content).
DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF = 0.25

# Tier 3 (semantic): NLI entailment score to count a sentence as "covered"
DEDUP_NLI_ENTAILMENT_THRESHOLD = 0.70

# NLI model (HuggingFace cross-encoder) -- lazy-loaded, CPU-safe
DEDUP_NLI_MODEL = "cross-encoder/nli-deberta-v3-large"

# Max sentence pairs to evaluate per slide pair (cap to control latency).
# If A has 10 sentences and B has 8, that's 80 pairs -- manageable.
# Very text-heavy slides may have 30+ sentences; cap at 200 total pairs.
DEDUP_NLI_MAX_PAIRS = 200

# ── Deduplication: Step 4 — extractive merge
# Step 4 builds a merged chunk from a candidate pair whose containment
# direction was determined in Step 3, re-embeds the merged text, creates
# a new Qdrant point, and deletes the two source points.
#
# Merge strategies by containment_direction:
#
#   a_equals_b / a_in_b  => "absorb": keep B's text as-is.
#                           B already contains everything in A.
#   b_in_a               => "absorb": keep A's text as-is.
#   overlap              => "union": extract unique sentences from each side
#                           and concatenate:
#                           • structural_incremental: difflib SequenceMatcher
#                             to find sentences in A not covered by B and
#                             vice versa. Unique sentences appended to the
#                             "larger" side.
#                           • semantic_incremental: same but NLI to identify
#                             uncovered sentences (those with entailment
#                             score < DEDUP_NLI_ENTAILMENT_THRESHOLD against
#                             all sentences on the other side).
#   visual_only          => "absorb": keep the slide with higher image_cosine
#                           confidence (in practice, the later slide B, since
#                           the pipeline processes slides in order and B was
#                           added after A).
#
# Chain handling: consecutive candidate pairs within the same deck are
# processed left-to-right. After merging pair (i, i+1) into merged point M,
# pair (i+1, i+2) is re-evaluated with M as the new "A" side. This ensures
# long build-up chains (e.g. slides 10→11→12→13→14→15→16) collapse into a
# single merged chunk rather than leaving orphaned intermediate points.
#
# SequenceMatcher threshold for "sentence covered" in structural union:
DEDUP_UNION_LEX_THRESHOLD = 0.85   # same as containment._LCS_MATCH_THRESHOLD

# Merged point ID prefix -- avoids collision with sequential integer IDs
# used by the baseline (which are 0..N-1). Merged point IDs are strings.
DEDUP_MERGED_ID_PREFIX = "merged_"

# CSV log of all merge operations (one row per merge action, not per pair)
DEDUP_MERGE_LOG_PATH = DATA_DIR / "dedup_merge_log.csv"

# Retrieval
TOP_K = 10                # number of chunks returned per query

# Generation
LLM_MODEL = "mistral"     # Ollama model tag; swap for "llama3.1" etc.
LLM_TEMPERATURE = 0.0     # deterministic for reproducibility
LLM_MAX_TOKENS = 512

SYSTEM_PROMPT = """\
You are a factual assistant. Answer the user's question using ONLY the \
context passages provided. Each passage corresponds to one slide from a \
presentation. If the answer is not contained in the context, \
say "I don't have enough information to answer that." Do not speculate.\
"""
