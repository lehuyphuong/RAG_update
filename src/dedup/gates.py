"""
Step 1+2 gate evaluation -- revised architecture: gate2-primary +
gate1-as-feature (see configs.settings for full rationale).

NEW FLOW:
  1. Compute ALL signals once (no early stopping).
  2. gate2_pass (text cosine + image cosine) is the PRIMARY candidate
     filter.  Pairs that fail go straight to "index as-is".
  3. For pairs that pass gate2, gate1 signals (sha256, pHash, Jaccard)
     classify merge_type -- they determine *how* to process, not *whether*.

merge_type values (assigned in priority order):
  "exact_duplicate"       sha256_exact=True
                          Byte-identical text; keep one copy.
  "structural_incremental" phash_low AND jaccard_high
                          Layout + lexical overlap; diff-based merge.
  "semantic_incremental"  only cosine passes, phash/jaccard don't agree
                          Reworded or paraphrased; NLI containment needed.
  "none"                  gate2 failed; not a candidate.

Step 3 (containment check) is implemented in src.dedup.containment.
After evaluate_pair() returns a GateResult with candidate_pair=True,
call check_containment(gate_result, text_a, text_b) and attach the
ContainmentResult fields to the GateResult via attach_containment().

Two entry points:
  compute_signals(chunk, text_vector, image_vector, has_image) -> ChunkSignals
  evaluate_pair(a, b) -> GateResult

Step 4 (extractive merge) is not yet implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from configs.settings import (
    DEDUP_IMAGE_COSINE_THRESHOLD,
    DEDUP_JACCARD_THRESHOLD,
    DEDUP_PHASH_HAMMING_THRESHOLD,
    DEDUP_TEXT_COSINE_THRESHOLD,
)
from src.dedup.signals import (
    cosine_similarity,
    jaccard_similarity,
    normalized_sha256,
    perceptual_hashes,
    text_shingles,
)


@dataclass
class ChunkSignals:
    """Precomputed per-chunk signals, reused across the two adjacent
    pairs a chunk participates in."""

    chunk_id: str
    deck_id: str
    slide_index: int
    text: str
    sha256: str | None
    shingles: set[str]
    phash: object | None  # imagehash.ImageHash | None
    dhash: object | None  # imagehash.ImageHash | None
    text_vector: list[float]
    image_vector: list[float]
    has_image: bool
    both_text_empty: bool   # True when both sides embed as " " (no text)


def compute_signals(
    chunk: dict,
    text_vector: list[float],
    image_vector: list[float],
    has_image: bool,
) -> ChunkSignals:
    """Compute all Step 1+2 signals for one chunk.

    `chunk` is the dict yielded by src.ingestion.chunker (must contain
    "chunk_id", "deck_id", "slide_index", "text", "image_path").
    `text_vector` / `image_vector` / `has_image` are the values yielded
    alongside it by src.ingestion.embedder.embed_chunks_batched -- NOT
    recomputed here, only reused.
    """
    image_path: Path | None = chunk.get("image_path")
    phash, dhash = perceptual_hashes(image_path if has_image else None)
    text = chunk["text"]

    return ChunkSignals(
        chunk_id=chunk["chunk_id"],
        deck_id=chunk["deck_id"],
        slide_index=chunk["slide_index"],
        text=text,
        sha256=normalized_sha256(text),
        shingles=text_shingles(text),
        phash=phash,
        dhash=dhash,
        text_vector=text_vector,
        image_vector=image_vector,
        has_image=has_image,
        both_text_empty=not text.strip(),
    )


# Sentinel used in the report to distinguish "not applicable" (gate2 failed)
# from merge_type values that represent real categories.
_NO_CANDIDATE = "none"


@dataclass
class GateResult:
    """Evaluation result for one adjacent slide pair (a, b),
    b.slide_index == a.slide_index + 1, same deck.

    Raw signals are always present regardless of gate outcomes, so the
    CSV report contains complete information for threshold analysis.
    """

    deck_id: str
    chunk_id_a: str
    chunk_id_b: str
    slide_index_a: int
    slide_index_b: int
    both_text_empty: bool   # True if BOTH slides have no extractable text

    # Gate 1 raw signals (always computed)
    sha256_exact: bool
    phash_hamming: int | None
    dhash_hamming: int | None
    jaccard: float
    # Convenience booleans for the classifier thresholds
    phash_low: bool
    jaccard_high: bool

    # Gate 2 raw signals (always computed)
    text_cosine: float
    image_cosine: float | None   # None when either side has fallback zero-vector

    # Gate 2 decision: PRIMARY candidate filter
    gate2_pass: bool

    # Gate 1 => merge_type classifier (only meaningful if gate2_pass) ──
    # Priority: exact_duplicate > structural_incremental > semantic_incremental
    merge_type: str   # "exact_duplicate" | "structural_incremental" |
                      # "semantic_incremental" | "none" (gate2 failed)

    # Overall: does this pair proceed to Step 3 (NLI containment)?
    # True iff gate2_pass is True.
    candidate_pair: bool

    # Step 3: containment check results
    # Populated by check_containment() AFTER evaluate_pair().
    # None until Step 3 has run for this pair.
    containment_direction: str | None = None    # see containment.py
    containment_confidence: float | None = None
    containment_r_a2b: float | None = None      # coverage of A by B
    containment_r_b2a: float | None = None      # coverage of B by A
    containment_n_sent_a: int | None = None
    containment_n_sent_b: int | None = None
    containment_tier: int | None = None         # 1, 2, or 3


def _classify_merge_type(
    sha256_exact: bool,
    phash_low: bool,
    jaccard_high: bool,
    both_text_empty: bool,
) -> str:
    """Classify the merge strategy for a gate2-passing candidate pair.

    Priority order (highest confidence first):
      1. exact_duplicate  -- byte-identical text; keep one copy
      2. structural_incremental -- same layout + large lexical overlap;
                                   diff-based LCS merge is reliable
      3. semantic_incremental   -- only cosine agrees; text was reworded,
                                   NLI containment check needed (Step 3)

    Special case: if both slides have empty text, visual signal alone
    decided gate2 -- NLI containment is meaningless, so we use image
    similarity to determine the merge (Step 4 will handle this as a
    sub-case of semantic_incremental).
    """
    if sha256_exact:
        return "exact_duplicate"
    if phash_low and jaccard_high:
        return "structural_incremental"
    return "semantic_incremental"


def evaluate_pair(a: ChunkSignals, b: ChunkSignals) -> GateResult:
    """Evaluate gate2 (primary filter) + gate1 (merge_type classifier)
    for adjacent pair (a, b)."""

    both_text_empty = a.both_text_empty and b.both_text_empty

    # Compute all signals
    sha256_exact = (
        a.sha256 is not None and b.sha256 is not None and a.sha256 == b.sha256
    )

    phash_hamming = (
        (a.phash - b.phash) if (a.phash is not None and b.phash is not None) else None
    )
    dhash_hamming = (
        (a.dhash - b.dhash) if (a.dhash is not None and b.dhash is not None) else None
    )

    jaccard = jaccard_similarity(a.shingles, b.shingles)

    phash_low = (
        phash_hamming is not None and phash_hamming <= DEDUP_PHASH_HAMMING_THRESHOLD
    )
    jaccard_high = jaccard >= DEDUP_JACCARD_THRESHOLD

    text_cosine = cosine_similarity(a.text_vector, b.text_vector)

    if a.has_image and b.has_image:
        image_cosine: float | None = cosine_similarity(a.image_vector, b.image_vector)
    else:
        image_cosine = None

    # Gate 2: primary filter
    if image_cosine is not None:
        gate2_pass = (
            text_cosine >= DEDUP_TEXT_COSINE_THRESHOLD
            and image_cosine >= DEDUP_IMAGE_COSINE_THRESHOLD
        )
    else:
        # Fallback: text-only when image unavailable
        gate2_pass = text_cosine >= DEDUP_TEXT_COSINE_THRESHOLD

    # Gate 1 => merge_type classifier
    if gate2_pass:
        merge_type = _classify_merge_type(
            sha256_exact, phash_low, jaccard_high, both_text_empty
        )
    else:
        merge_type = _NO_CANDIDATE

    candidate_pair = gate2_pass

    return GateResult(
        deck_id=a.deck_id,
        chunk_id_a=a.chunk_id,
        chunk_id_b=b.chunk_id,
        slide_index_a=a.slide_index,
        slide_index_b=b.slide_index,
        both_text_empty=both_text_empty,
        sha256_exact=sha256_exact,
        phash_hamming=phash_hamming,
        dhash_hamming=dhash_hamming,
        jaccard=round(jaccard, 4),
        phash_low=phash_low,
        jaccard_high=jaccard_high,
        text_cosine=round(text_cosine, 4),
        image_cosine=round(image_cosine, 4) if image_cosine is not None else None,
        gate2_pass=gate2_pass,
        merge_type=merge_type,
        candidate_pair=candidate_pair,
    )
