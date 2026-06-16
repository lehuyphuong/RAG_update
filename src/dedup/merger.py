"""
Step 4 — extractive merge: builds a merged chunk from a candidate pair,
re-embeds the merged text, creates a new Qdrant point, and deletes the
two source points.

Public entry point:

    results = merge_candidates(candidate_pairs, chunk_store, qdrant_client)

where:
  candidate_pairs  -- list of GateResult (candidate_pair=True, containment
                      fields populated by Step 3)
  chunk_store      -- dict[chunk_id -> {text, image_path, deck_id,
                      deck_title, slide_index, point_id, has_image,
                      image_vector}]  (built by ingest.py during the run)
  qdrant_client    -- connected QdrantClient instance

Returns a list of MergeAction (one per merge performed), also written to
DEDUP_MERGE_LOG_PATH as CSV.

Merge strategies (see configs.settings for full rationale):
  absorb   -- keep one side's text as-is (direction a_equals_b/a_in_b/
              b_in_a/visual_only)
  union    -- extract unique sentences from each side and concatenate
              (direction overlap, both structural and semantic)

Chain handling: consecutive pairs in the same deck are resolved left-to-
right.  After merging pair (i, i+1) => merged point M, the next pair
(i+1, i+2) is re-evaluated with M as the new left side so long build-up
chains collapse into a single point.
"""

from __future__ import annotations

import csv
import logging
import uuid
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING

from qdrant_client.http.models import PointStruct

from configs.settings import (
    COLLECTION_NAME,
    DEDUP_MERGE_LOG_PATH,
    DEDUP_NLI_ENTAILMENT_THRESHOLD,
    DEDUP_NLI_MAX_PAIRS,
    DEDUP_NLI_MODEL,
    DEDUP_UNION_LEX_THRESHOLD,
    IMAGE_VECTOR_NAME,
    TEXT_VECTOR_NAME,
)
from src.dedup.containment import _split_sentences

if TYPE_CHECKING:
    from src.dedup.gates import GateResult

logger = logging.getLogger(__name__)

# MergeAction (log entry)

@dataclass
class MergeAction:
    """One row in the merge log CSV."""
    merged_point_id: str
    deck_id: str
    deck_title: str
    source_chunk_ids: str          # comma-separated
    source_point_ids: str          # comma-separated ints
    source_slide_indices: str      # comma-separated
    merge_strategy: str            # "absorb" | "union"
    containment_direction: str
    merge_type: str
    n_sentences_before_a: int
    n_sentences_before_b: int
    n_sentences_merged: int
    n_unique_from_a: int
    n_unique_from_b: int
    text_preview: str              # first 120 chars of merged text


# NLI lazy-load (reuse from containment module)

_nli_model = None


def _get_nli_model():
    global _nli_model
    if _nli_model is not None:
        return _nli_model
    from sentence_transformers import CrossEncoder
    logger.info("Loading NLI model for Step 4 union: %s (CPU)", DEDUP_NLI_MODEL)
    _nli_model = CrossEncoder(DEDUP_NLI_MODEL, num_labels=3, device="cpu")
    logger.info("NLI model loaded.")
    return _nli_model


# Sentence-level unique extraction

def _lex_unique(source: list[str], reference: list[str]) -> list[str]:
    """Return sentences in `source` not covered by any sentence in `reference`
    (SequenceMatcher ratio < DEDUP_UNION_LEX_THRESHOLD)."""
    unique = []
    for s in source:
        covered = any(
            SequenceMatcher(None, s.lower(), r.lower()).ratio() >= DEDUP_UNION_LEX_THRESHOLD
            for r in reference
        )
        if not covered:
            unique.append(s)
    return unique


def _nli_unique(source: list[str], reference: list[str]) -> list[str]:
    """Return sentences in `source` not entailed by any sentence in `reference`
    (NLI entailment score < DEDUP_NLI_ENTAILMENT_THRESHOLD)."""
    if not source or not reference:
        return source

    import numpy as np
    model = _get_nli_model()

    pairs = [(r, s) for s in source for r in reference]
    if len(pairs) > DEDUP_NLI_MAX_PAIRS:
        pairs = pairs[:DEDUP_NLI_MAX_PAIRS]

    scores = model.predict(pairs, apply_softmax=True)
    entailment = scores[:, 1]   # label 1 = entailment

    n_r = len(reference)
    unique = []
    for si, s in enumerate(source):
        start = si * n_r
        end = start + n_r
        if end > len(entailment):
            unique.append(s)
            continue
        max_ent = float(np.max(entailment[start:end]))
        if max_ent < DEDUP_NLI_ENTAILMENT_THRESHOLD:
            unique.append(s)
    return unique


# Core merge text builders

def _build_merged_text(
    text_a: str,
    text_b: str,
    direction: str,
    merge_type: str,
) -> tuple[str, int, int, int, int]:
    """Build merged text string.

    Returns (merged_text, n_sent_a, n_sent_b, n_unique_a, n_unique_b).
    """
    sents_a = _split_sentences(text_a)
    sents_b = _split_sentences(text_b)

    # absorb strategies (keep one side)
    if direction in ("a_equals_b", "a_in_b"):
        # B already contains A — keep B
        return text_b, len(sents_a), len(sents_b), 0, len(sents_b)

    if direction == "b_in_a":
        # A already contains B — keep A
        return text_a, len(sents_a), len(sents_b), len(sents_a), 0

    if direction == "visual_only":
        # No text on either side — keep B (slide "after" in sequence)
        return text_b, 0, 0, 0, 0

    # union strategy (overlap)
    # Identify unique sentences on each side, append to the larger side.
    if merge_type == "structural_incremental":
        unique_a = _lex_unique(sents_a, sents_b)
        unique_b = _lex_unique(sents_b, sents_a)
    else:
        # semantic_incremental: use NLI
        unique_a = _nli_unique(sents_a, sents_b)
        unique_b = _nli_unique(sents_b, sents_a)

    # Base = B (later slide, typically more complete); append unique_a last
    # so the "new" information from A is appended without disrupting B's flow.
    merged_sents = sents_b + [s for s in unique_a if s not in sents_b]
    merged_text = "\n".join(merged_sents)

    return (
        merged_text,
        len(sents_a),
        len(sents_b),
        len(unique_a),
        len(unique_b),
    )


# Chain resolver

def _resolve_chains(
    candidates: list[GateResult],
) -> list[list[GateResult]]:
    """Group candidate pairs into chains of consecutive slides.

    A chain is a maximal sequence of pairs (i→i+1), (i+1→i+2), ...
    within the same deck.  Single isolated pairs form chains of length 1.
    """
    if not candidates:
        return []

    sorted_cands = sorted(
        candidates,
        key=lambda r: (r.deck_id, r.slide_index_a),
    )

    chains: list[list[GateResult]] = []
    current_chain: list[GateResult] = [sorted_cands[0]]

    for pair in sorted_cands[1:]:
        prev = current_chain[-1]
        if (
            pair.deck_id == prev.deck_id
            and int(pair.slide_index_a) == int(prev.slide_index_b)
        ):
            current_chain.append(pair)
        else:
            chains.append(current_chain)
            current_chain = [pair]

    chains.append(current_chain)
    return chains


# Public entry point

def merge_candidates(
    candidates: list[GateResult],
    chunk_store: dict,
    client,
) -> list[MergeAction]:
    """Execute Step 4 for all candidate pairs.

    Args:
        candidates  : list of GateResult with containment fields populated.
        chunk_store : dict mapping chunk_id => chunk info dict with keys:
                      text, image_path, deck_id, deck_title, slide_index,
                      point_id (int), has_image, image_vector (list[float]).
        client      : connected QdrantClient.

    Returns list of MergeAction (also written to DEDUP_MERGE_LOG_PATH).
    """
    from src.ingestion.embedder import embed_texts

    actions: list[MergeAction] = []
    # Track: chunk_id => new merged chunk_id (if chunk was merged into another)
    absorbed: dict[str, str] = {}
    # Track: chunk_id => latest chunk info (updated as merges happen in chains)
    live_store: dict = dict(chunk_store)

    chains = _resolve_chains(candidates)
    logger.info(
        "Step 4: %d candidate pairs organised into %d chain(s).",
        len(candidates), len(chains),
    )

    for chain in chains:
        for pair in chain:
            # Resolve actual chunk_ids (may have been merged already in chain)
            cid_a = pair.chunk_id_a
            cid_b = pair.chunk_id_b

            # Follow absorption chain
            while cid_a in absorbed:
                cid_a = absorbed[cid_a]
            while cid_b in absorbed:
                cid_b = absorbed[cid_b]

            if cid_a == cid_b:
                logger.debug("Pair already collapsed to same chunk (%s) — skip.", cid_a)
                continue

            info_a = live_store.get(cid_a)
            info_b = live_store.get(cid_b)

            if info_a is None or info_b is None:
                logger.warning(
                    "chunk_store missing %s or %s — skipping pair.",
                    cid_a, cid_b,
                )
                continue

            direction = pair.containment_direction or "overlap"
            merge_type = pair.merge_type

            # Build merged text
            merged_text, n_sa, n_sb, n_ua, n_ub = _build_merged_text(
                text_a=info_a["text"],
                text_b=info_b["text"],
                direction=direction,
                merge_type=merge_type,
            )

            # Re-embed merged text
            try:
                text_vectors = embed_texts([merged_text])
                merged_text_vec = text_vectors[0]
            except Exception as exc:
                logger.warning(
                    "embed_texts failed for merged chunk (%s+%s): %s — using B vector.",
                    cid_a, cid_b, exc,
                )
                merged_text_vec = info_b["text_vector"]

            # Choose image vector
            # Use B's image vector (later slide, or higher cosine side).
            # For b_in_a direction, use A's image vector instead.
            if direction == "b_in_a":
                merged_img_vec = info_a["image_vector"]
                rep_image_source = cid_a
            else:
                merged_img_vec = info_b["image_vector"]
                rep_image_source = cid_b

            # Create new merged Qdrant point
            merged_id = str(uuid.uuid4())
            merged_point = PointStruct(
                id=merged_id,
                vector={
                    TEXT_VECTOR_NAME: merged_text_vec,
                    IMAGE_VECTOR_NAME: merged_img_vec,
                },
                payload={
                    "chunk_id": merged_id,
                    "deck_id": info_b["deck_id"],
                    "deck_title": info_b["deck_title"],
                    "slide_index": info_b["slide_index"],
                    "text": merged_text,
                    "has_image": info_b.get("has_image", False),
                    "merge_type": merge_type,
                    "containment_direction": direction,
                    "source_chunk_ids": [cid_a, cid_b],
                    "source_slide_indices": [
                        info_a["slide_index"],
                        info_b["slide_index"],
                    ],
                    "representative_image_source": rep_image_source,
                },
            )

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[merged_point],
                wait=True,
            )

            # Delete source points
            ids_to_delete = [info_a["point_id"], info_b["point_id"]]
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=ids_to_delete,
                wait=True,
            )

            logger.info(
                "Merged (%s + %s) => %s  [%s / %s]  deleted ids=%s",
                cid_a, cid_b, merged_id, direction, merge_type, ids_to_delete,
            )

            # Update live_store for chain carry-forward
            merged_info = {
                "text": merged_text,
                "image_path": info_b.get("image_path"),
                "deck_id": info_b["deck_id"],
                "deck_title": info_b["deck_title"],
                "slide_index": info_b["slide_index"],
                "point_id": merged_id,
                "has_image": info_b.get("has_image", False),
                "image_vector": merged_img_vec,
                "text_vector": merged_text_vec,
            }
            live_store[merged_id] = merged_info
            absorbed[cid_a] = merged_id
            absorbed[cid_b] = merged_id

            action = MergeAction(
                merged_point_id=merged_id,
                deck_id=info_b["deck_id"],
                deck_title=info_b["deck_title"],
                source_chunk_ids=f"{cid_a},{cid_b}",
                source_point_ids=f"{info_a['point_id']},{info_b['point_id']}",
                source_slide_indices=f"{info_a['slide_index']},{info_b['slide_index']}",
                merge_strategy="absorb" if direction != "overlap" else "union",
                containment_direction=direction,
                merge_type=merge_type,
                n_sentences_before_a=n_sa,
                n_sentences_before_b=n_sb,
                n_sentences_merged=len(_split_sentences(merged_text)),
                n_unique_from_a=n_ua,
                n_unique_from_b=n_ub,
                text_preview=merged_text[:120].replace("\n", " "),
            )
            actions.append(action)

    # Write merge log CSV
    if actions:
        fields = list(asdict(actions[0]).keys())
        with open(DEDUP_MERGE_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for a in actions:
                writer.writerow(asdict(a))
        logger.info("Merge log written: %s (%d actions)", DEDUP_MERGE_LOG_PATH, len(actions))

    return actions