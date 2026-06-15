"""
Step 1 (lexical gate) and Step 2 (semantic + visual gate) -- adjacent-
slide candidate-pair evaluation.

This module is INSTRUMENTATION ONLY at this stage (see src.dedup
package docstring): it scores every adjacent slide pair and reports
the result, but does not yet trigger Step 3 (NLI containment) or
Step 4 (extractive merge) -- those are not implemented yet.

Two entry points:
  - compute_signals(chunk, text_vector, image_vector, has_image)
        -> ChunkSignals
    Precomputes everything needed for the *next* pair comparison,
    once per chunk (each chunk participates in up to two adjacent
    pairs -- as the second slide of pair (i-1, i) and the first slide
    of pair (i, i+1) -- so signals are computed once and reused).

  - evaluate_pair(a: ChunkSignals, b: ChunkSignals) -> GateResult
    Combines Step 1 + Step 2 signals for one adjacent pair (a, b)
    where b.slide_index == a.slide_index + 1 within the same deck,
    and applies the gate thresholds from configs.settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from configs.settings import (
    DEDUP_GATE1_LOGIC,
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


def compute_signals(
    chunk: dict,
    text_vector: list[float],
    image_vector: list[float],
    has_image: bool,
) -> ChunkSignals:
    """Compute all Step 1 + Step 2 signals for one chunk.

    `chunk` is the dict yielded by src.ingestion.chunker (must contain
    "chunk_id", "deck_id", "slide_index", "text", "image_path").
    `text_vector` / `image_vector` / `has_image` are the values yielded
    alongside it by src.ingestion.embedder.embed_chunks_batched -- these
    are NOT recomputed here, only reused.
    """
    image_path: Path | None = chunk.get("image_path")
    # Only hash the image if it actually rendered; has_image already
    # encodes that (see embedder.embed_images fallback).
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
    )


@dataclass
class GateResult:
    """Gate scores and pass/fail decisions for one adjacent slide pair
    (a, b) where b.slide_index == a.slide_index + 1, same deck."""

    deck_id: str
    chunk_id_a: str
    chunk_id_b: str
    slide_index_a: int
    slide_index_b: int

    # Step 1 raw signals
    sha256_exact: bool
    phash_hamming: int | None
    dhash_hamming: int | None
    jaccard: float

    # Step 1 gate decisions (both computed regardless of DEDUP_GATE1_LOGIC,
    # so the report can be used to compare AND vs OR after the fact)
    gate1_and: bool
    gate1_or: bool
    gate1_pass: bool  # = gate1_and or gate1_or, selected by DEDUP_GATE1_LOGIC

    # Step 2 raw signals
    text_cosine: float
    image_cosine: float | None  # None if either side has no rendered image

    # Step 2 gate decision (meaningful only if gate1_pass is True; still
    # computed either way so the report is comparable across all pairs)
    gate2_pass: bool

    # Overall: would this pair proceed to Step 3 (containment check)?
    # Step 3 is not implemented yet -- this flag marks what WOULD happen.
    candidate_pair: bool


def evaluate_pair(a: ChunkSignals, b: ChunkSignals) -> GateResult:
    """Evaluate Step 1 + Step 2 gates for adjacent pair (a, b)."""

    # ── Step 1: lexical gate ────────────────────────────────────────────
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

    phash_low = phash_hamming is not None and phash_hamming <= DEDUP_PHASH_HAMMING_THRESHOLD
    jaccard_high = jaccard >= DEDUP_JACCARD_THRESHOLD

    gate1_and = sha256_exact or (phash_low and jaccard_high)
    gate1_or = sha256_exact or phash_low or jaccard_high
    gate1_pass = gate1_and if DEDUP_GATE1_LOGIC == "AND" else gate1_or

    # ── Step 2: semantic + visual gate ──────────────────────────────────
    text_cosine = cosine_similarity(a.text_vector, b.text_vector)

    if a.has_image and b.has_image:
        image_cosine = cosine_similarity(a.image_vector, b.image_vector)
        gate2_pass = (
            text_cosine >= DEDUP_TEXT_COSINE_THRESHOLD
            and image_cosine >= DEDUP_IMAGE_COSINE_THRESHOLD
        )
    else:
        # At least one side has the CLIP fallback zero-vector (render
        # failed) -- image cosine is meaningless. Fall back to text-only
        # for the gate-2 decision.
        image_cosine = None
        gate2_pass = text_cosine >= DEDUP_TEXT_COSINE_THRESHOLD

    candidate_pair = gate1_pass and gate2_pass

    return GateResult(
        deck_id=a.deck_id,
        chunk_id_a=a.chunk_id,
        chunk_id_b=b.chunk_id,
        slide_index_a=a.slide_index,
        slide_index_b=b.slide_index,
        sha256_exact=sha256_exact,
        phash_hamming=phash_hamming,
        dhash_hamming=dhash_hamming,
        jaccard=round(jaccard, 4),
        gate1_and=gate1_and,
        gate1_or=gate1_or,
        gate1_pass=gate1_pass,
        text_cosine=round(text_cosine, 4),
        image_cosine=round(image_cosine, 4) if image_cosine is not None else None,
        gate2_pass=gate2_pass,
        candidate_pair=candidate_pair,
    )
