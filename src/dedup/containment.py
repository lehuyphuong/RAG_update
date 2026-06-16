"""
Step 3 — containment check: determines the direction of containment for
gate2-passing candidate pairs.

Output per pair:
  containment_direction  : str
      "a_equals_b"   — exact duplicate (Tier 1)
      "a_in_b"       — slide A is a subset of slide B (merge = B + unique_A)
      "b_in_a"       — slide B is a subset of slide A (merge = A + unique_B)
      "overlap"      — both slides contribute unique content (2-way union)
      "visual_only"  — both slides have no text; direction from image signal
      "unknown"      — could not determine (e.g. NLI inconclusive)
  containment_confidence : float 0-1

Three tiers, one public entry point:

    result = check_containment(gate_result, chunk_a_text, chunk_b_text)

Tier 1 (exact_duplicate): O(0) — returns immediately.
Tier 2 (structural_incremental): LCS/SequenceMatcher at sentence level.
    Uses stdlib only (difflib). No model required.
Tier 3 (semantic_incremental): NLI cross-encoder at sentence level.
    Uses HuggingFace cross-encoder/nli-deberta-v3-large, lazy-loaded.
    Sub-case both_text_empty => "visual_only" (no NLI needed).

See configs.settings for all thresholds and the model identifier.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from configs.settings import (
    DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF,
    DEDUP_NLI_ENTAILMENT_THRESHOLD,
    DEDUP_NLI_MAX_PAIRS,
    DEDUP_NLI_MODEL,
)

if TYPE_CHECKING:
    from src.dedup.gates import GateResult

logger = logging.getLogger(__name__)

# Sentence splitter
_SENT_RE = re.compile(r"(?<=[.!?])\s+|(?<=\n)")


def _split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentence-level units.

    Falls back to bullet/newline splitting when no sentence-ending
    punctuation is found (common in slide text that uses short phrases
    without terminal punctuation). Each unit is stripped and deduplicated
    to avoid scoring identical lines multiple times within the same slide.
    """
    parts = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
    if not parts:
        parts = [s.strip() for s in text.splitlines() if s.strip()]
    if not parts and text.strip():
        parts = [text.strip()]
    # Dedup while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


# ContainmentResult

@dataclass
class ContainmentResult:
    """Output of check_containment() for one candidate pair."""

    containment_direction: str   # see module docstring for values
    containment_confidence: float
    r_a2b: float | None          # coverage of A's sentences by B (0-1)
    r_b2a: float | None          # coverage of B's sentences by A (0-1)
    n_sentences_a: int
    n_sentences_b: int
    tier: int                    # 1, 2, or 3 (which method was used)


# Direction logic (shared by Tier 2 and Tier 3)

def _direction_from_coverage(
    r_a2b: float,
    r_b2a: float,
) -> tuple[str, float]:
    """Infer containment direction from coverage ratios.

    r_a2b : fraction of A sentences covered by B  (high = B contains A)
    r_b2a : fraction of B sentences covered by A  (high = A contains B)

    Returns (direction, confidence).
    """
    diff = r_a2b - r_b2a

    if r_a2b >= 0.99 and r_b2a >= 0.99:
        # Both sides fully cover each other -- effectively equal
        return "a_equals_b", 1.0

    if abs(diff) < DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF:
        # Coverage is too balanced to pick a clear direction
        confidence = 1.0 - abs(diff) / DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF
        return "overlap", round(confidence, 3)

    if diff > 0:
        # B covers more of A than A covers B => A is "inside" B
        confidence = min(1.0, diff + 0.5 * r_a2b)
        return "a_in_b", round(min(1.0, confidence), 3)
    else:
        # A covers more of B than B covers A => B is "inside" A
        confidence = min(1.0, -diff + 0.5 * r_b2a)
        return "b_in_a", round(min(1.0, confidence), 3)


# Tier 1: exact_duplicate

def _tier1_exact(n_a: int, n_b: int) -> ContainmentResult:
    return ContainmentResult(
        containment_direction="a_equals_b",
        containment_confidence=1.0,
        r_a2b=1.0,
        r_b2a=1.0,
        n_sentences_a=n_a,
        n_sentences_b=n_b,
        tier=1,
    )


# Tier 2: structural_incremental (LCS / SequenceMatcher)

def _lcs_coverage(sents_a: list[str], sents_b: list[str]) -> float:
    """Fraction of sents_a that are 'covered' by sents_b using SequenceMatcher.

    A sentence s_a is "covered" if there exists s_b in sents_b with
    SequenceMatcher ratio >= 0.85 (allows minor wording differences that
    survive a diff-based edit: capitalisation, punctuation, extra words).
    This threshold is intentionally higher than the NLI threshold because
    SequenceMatcher is lexical -- it cannot catch paraphrase -- so a high
    ratio here means the text is genuinely near-identical.
    """
    _LEX_MATCH_THRESHOLD = 0.85
    covered = 0
    for sa in sents_a:
        for sb in sents_b:
            ratio = SequenceMatcher(None, sa.lower(), sb.lower()).ratio()
            if ratio >= _LEX_MATCH_THRESHOLD:
                covered += 1
                break
    return covered / len(sents_a) if sents_a else 0.0


def _tier2_structural(
    sents_a: list[str], sents_b: list[str]
) -> ContainmentResult:
    r_a2b = _lcs_coverage(sents_a, sents_b)
    r_b2a = _lcs_coverage(sents_b, sents_a)
    direction, confidence = _direction_from_coverage(r_a2b, r_b2a)
    return ContainmentResult(
        containment_direction=direction,
        containment_confidence=confidence,
        r_a2b=round(r_a2b, 3),
        r_b2a=round(r_b2a, 3),
        n_sentences_a=len(sents_a),
        n_sentences_b=len(sents_b),
        tier=2,
    )


# ── Tier 3: semantic_incremental (NLI cross-encoder)

_nli_model = None   # lazy-loaded singleton


def _load_nli_model():
    """Lazy-load the NLI cross-encoder on first use.

    Loads on CPU by default (RTX 1050 VRAM is occupied by CLIP at
    ingest time).  Loading takes ~5-10 s the first time (model download
    ~1.4 GB); subsequent calls in the same process are instantaneous.
    """
    global _nli_model
    if _nli_model is not None:
        return _nli_model

    from sentence_transformers import CrossEncoder
    logger.info("Loading NLI model: %s (CPU)", DEDUP_NLI_MODEL)
    _nli_model = CrossEncoder(DEDUP_NLI_MODEL, num_labels=3, device="cpu")
    logger.info("NLI model loaded.")
    return _nli_model


def _nli_coverage(
    premise_sents: list[str],
    hypothesis_sents: list[str],
    model,
) -> float:
    """Fraction of hypothesis sentences entailed by at least one premise.

    For each h in hypothesis_sents, we check whether any p in
    premise_sents entails h. Entailment score is the softmax probability
    of the ENTAILMENT label (label index 1 for DeBERTa cross-encoder with
    3 labels: contradiction=0, entailment=1, neutral=2).

    The max-entailment score across all premises is compared to
    DEDUP_NLI_ENTAILMENT_THRESHOLD.
    """
    if not premise_sents or not hypothesis_sents:
        return 0.0

    import numpy as np

    pairs = [
        (p, h)
        for h in hypothesis_sents
        for p in premise_sents
    ]
    if len(pairs) > DEDUP_NLI_MAX_PAIRS:
        logger.debug(
            "NLI pair cap hit (%d pairs => %d); truncating.",
            len(pairs), DEDUP_NLI_MAX_PAIRS,
        )
        pairs = pairs[:DEDUP_NLI_MAX_PAIRS]

    scores = model.predict(pairs, apply_softmax=True)
    # DeBERTa cross-encoder label order: contradiction=0, entailment=1, neutral=2
    entailment_scores = scores[:, 1]

    n_h = len(hypothesis_sents)
    n_p = len(premise_sents)
    covered = 0
    for hi in range(n_h):
        start = hi * n_p
        end = start + n_p
        # guard against pair truncation
        if end > len(entailment_scores):
            break
        max_ent = float(np.max(entailment_scores[start:end]))
        if max_ent >= DEDUP_NLI_ENTAILMENT_THRESHOLD:
            covered += 1

    return covered / n_h if n_h > 0 else 0.0


def _tier3_semantic(
    sents_a: list[str],
    sents_b: list[str],
    both_text_empty: bool,
    image_cosine: float | None,
) -> ContainmentResult:
    """Step 3 for semantic_incremental pairs."""

    # Sub-case: no text on either side — visual-only decision
    if both_text_empty:
        return ContainmentResult(
            containment_direction="visual_only",
            containment_confidence=image_cosine if image_cosine is not None else 0.0,
            r_a2b=None,
            r_b2a=None,
            n_sentences_a=0,
            n_sentences_b=0,
            tier=3,
        )

    # Normal case: use NLI
    try:
        model = _load_nli_model()
    except Exception as exc:
        logger.warning("NLI model load failed: %s — returning 'unknown'", exc)
        return ContainmentResult(
            containment_direction="unknown",
            containment_confidence=0.0,
            r_a2b=None,
            r_b2a=None,
            n_sentences_a=len(sents_a),
            n_sentences_b=len(sents_b),
            tier=3,
        )

    # r_a2b: fraction of A covered by B (B as premise, A as hypothesis)
    r_a2b = _nli_coverage(
        premise_sents=sents_b,
        hypothesis_sents=sents_a,
        model=model,
    )
    # r_b2a: fraction of B covered by A (A as premise, B as hypothesis)
    r_b2a = _nli_coverage(
        premise_sents=sents_a,
        hypothesis_sents=sents_b,
        model=model,
    )

    direction, confidence = _direction_from_coverage(r_a2b, r_b2a)
    return ContainmentResult(
        containment_direction=direction,
        containment_confidence=confidence,
        r_a2b=round(r_a2b, 3),
        r_b2a=round(r_b2a, 3),
        n_sentences_a=len(sents_a),
        n_sentences_b=len(sents_b),
        tier=3,
    )


# Public entry point

def check_containment(
    gate_result: GateResult,
    text_a: str,
    text_b: str,
) -> ContainmentResult:
    """Run Step 3 containment check for a gate2-passing candidate pair.

    Args:
        gate_result : the GateResult from evaluate_pair() — must have
                      candidate_pair=True.
        text_a      : raw text of slide A (chunk["text"]).
        text_b      : raw text of slide B (chunk["text"]).

    Returns:
        ContainmentResult with direction, confidence, coverage ratios,
        sentence counts, and which tier was used.
    """
    mt = gate_result.merge_type

    # Tier 1 — exact_duplicate: no text analysis needed
    if mt == "exact_duplicate":
        # Still split to populate sentence counts for the report
        sents_a = _split_sentences(text_a)
        sents_b = _split_sentences(text_b)
        return _tier1_exact(len(sents_a), len(sents_b))

    sents_a = _split_sentences(text_a)
    sents_b = _split_sentences(text_b)

    # Tier 2 — structural_incremental: LCS coverage
    if mt == "structural_incremental":
        return _tier2_structural(sents_a, sents_b)

    # Tier 3 — semantic_incremental: NLI (+ visual_only sub-case)
    if mt == "semantic_incremental":
        return _tier3_semantic(
            sents_a,
            sents_b,
            both_text_empty=gate_result.both_text_empty,
            image_cosine=gate_result.image_cosine,
        )

    # Fallback (should not reach here for valid candidate pairs)
    logger.warning(
        "check_containment called with unexpected merge_type=%s for %s→%s",
        mt, gate_result.chunk_id_a, gate_result.chunk_id_b,
    )
    return ContainmentResult(
        containment_direction="unknown",
        containment_confidence=0.0,
        r_a2b=None,
        r_b2a=None,
        n_sentences_a=len(_split_sentences(text_a)),
        n_sentences_b=len(_split_sentences(text_b)),
        tier=0,
    )