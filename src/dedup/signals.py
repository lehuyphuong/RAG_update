"""
Low-level similarity signals for Step 1 (lexical gate) and Step 2
(semantic + visual gate) of the dedup pipeline.

Step 1 -- lexical gate:
  - normalized_sha256: exact-duplicate detection on normalized text
  - perceptual_hashes: pHash + dHash of the rendered slide image,
    compared via Hamming distance (layout similarity)
  - text_shingles / jaccard_similarity: word n-gram overlap (lexical
    similarity)

  Note on "MinHash-Jaccard": MinHash is an approximation technique for
  estimating Jaccard similarity cheaply when comparing very many pairs
  (e.g. all-pairs across a large corpus). This phase only evaluates
  ADJACENT slide pairs within the same deck -- O(n) total pairs -- so
  the EXACT Jaccard similarity over shingle sets is computed directly.
  This is cheaper AND strictly more accurate than the MinHash
  approximation at this scale. If a future extension compares all-pairs
  (O(n^2)) or cross-deck candidates, MinHash-LSH would become the
  appropriate technique and should replace jaccard_similarity() below.

Step 2 -- semantic + visual gate:
  - cosine_similarity: used on the SAME text (nomic) and image (CLIP)
    vectors already computed for indexing -- not recomputed, reused.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import imagehash
from PIL import Image

from configs.settings import DEDUP_SHINGLE_SIZE

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalized_sha256(text: str) -> str | None:
    """SHA-256 of normalized (lowercased, stripped) text.

    Returns None for empty/whitespace-only text. Two slides that both
    have no extractable text should NOT be scored as an "exact match" --
    absence of text carries no information about content similarity.
    """
    norm = text.strip().lower()
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def text_shingles(text: str, n: int = DEDUP_SHINGLE_SIZE) -> set[str]:
    """Word n-gram ("shingle") set used for Jaccard similarity.

    Falls back to a single shingle (the whole word sequence) if the
    text has fewer than n words. Returns an empty set for empty text.
    """
    words = _WORD_RE.findall(text.lower())
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity |A ∩ B| / |A ∪ B|.

    Returns 0.0 if either set is empty -- including the both-empty case.
    Two slides with no text should not be scored as "identical text";
    0.0 means "no evidence of textual overlap either way", letting the
    pHash/CLIP signals decide instead.
    """
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def perceptual_hashes(
    image_path: Path | None,
) -> tuple[imagehash.ImageHash | None, imagehash.ImageHash | None]:
    """Returns (pHash, dHash) for a rendered slide image.

    Returns (None, None) if image_path is None or the image fails to
    load. Hamming distance between two ImageHash objects is computed
    via the `-` operator (e.g. `hash_a - hash_b`).
    """
    if image_path is None:
        return None, None
    try:
        img = Image.open(image_path)
        return imagehash.phash(img), imagehash.dhash(img)
    except Exception:  # noqa: BLE001 -- unreadable image, treat as missing
        return None, None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Returns 0.0 if either vector has zero norm -- this is the case for
    the CLIP fallback zero-vector used when a slide's image failed to
    render (payload "has_image": false). A zero-norm vector has no
    direction, so "similarity" to anything is undefined; 0.0 is the
    conservative choice (treated as "not similar").
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
