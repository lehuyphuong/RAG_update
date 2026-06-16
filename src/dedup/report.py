"""
CSV report writer and summary statistics for the revised dedup gate
architecture (gate2-primary + gate1-as-feature).

CSV schema change vs previous version:
  REMOVED : gate1_and, gate1_or, gate1_pass  (no longer hard gates)
  ADDED   : merge_type, phash_low, jaccard_high, both_text_empty

DedupSummary now reports:
  - gate2 pass rate (the primary filter)
  - breakdown of candidate pairs by merge_type
  - pairs with both_text_empty (visual-only decision)
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from pathlib import Path

from src.dedup.gates import GateResult

logger = logging.getLogger(__name__)

_FIELDS = [
    "deck_id",
    "slide_index_a",
    "slide_index_b",
    "chunk_id_a",
    "chunk_id_b",
    "both_text_empty",
    # Gate 1 raw signals (features, not hard gates)
    "sha256_exact",
    "phash_hamming",
    "dhash_hamming",
    "jaccard",
    "phash_low",
    "jaccard_high",
    # Gate 2 (primary filter)
    "text_cosine",
    "image_cosine",
    "gate2_pass",
    # merge_type classification
    "merge_type",
    # Overall
    "candidate_pair",
    # Step 3: containment check (None for non-candidates)
    "containment_direction",
    "containment_confidence",
    "containment_r_a2b",
    "containment_r_b2a",
    "containment_n_sent_a",
    "containment_n_sent_b",
    "containment_tier",
]


class DedupReportWriter:
    """Writes one CSV row per evaluated adjacent slide pair.

    The file is overwritten at the start of each run -- the report
    reflects only the decks processed in the current run.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=_FIELDS)
        self._writer.writeheader()

    def write(self, result: GateResult) -> None:
        row = {field: getattr(result, field) for field in _FIELDS}
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()


class DedupSummary:
    """Accumulates counts across all evaluated adjacent pairs."""

    def __init__(self) -> None:
        self.total_pairs = 0
        self.gate2_pass = 0
        self.both_text_empty = 0
        self.merge_type_counts: Counter = Counter()
        self.containment_direction_counts: Counter = Counter()
        self.containment_tier_counts: Counter = Counter()

    def add(self, result: GateResult) -> None:
        self.total_pairs += 1
        if result.gate2_pass:
            self.gate2_pass += 1
            self.merge_type_counts[result.merge_type] += 1
        if result.both_text_empty:
            self.both_text_empty += 1
        if result.containment_direction is not None:
            self.containment_direction_counts[result.containment_direction] += 1
            self.containment_tier_counts[result.containment_tier] += 1

    def log_summary(self) -> None:
        n = self.total_pairs
        if n == 0:
            logger.info("Dedup: no adjacent slide pairs evaluated.")
            return

        def pct(x: int, total: int = n) -> str:
            return f"{x}/{total} ({100 * x / total:.1f}%)"

        logger.info("-" * 60)
        logger.info("DEDUP GATE SUMMARY (gate2-primary + Step 3 containment)")
        logger.info("-" * 60)
        logger.info("Adjacent slide pairs evaluated          : %d", n)
        logger.info("  both_text_empty (visual-only decision): %s", pct(self.both_text_empty))
        logger.info("")
        logger.info("Gate 2 (primary filter)                 : %s", pct(self.gate2_pass))
        logger.info("")
        logger.info("Candidate pairs by merge_type:")
        for mt in ("exact_duplicate", "structural_incremental", "semantic_incremental"):
            c = self.merge_type_counts.get(mt, 0)
            logger.info(
                "  %-28s: %s  (of %d candidates)",
                mt, pct(c, self.gate2_pass) if self.gate2_pass else "0",
                self.gate2_pass,
            )

        n_step3 = sum(self.containment_direction_counts.values())
        if n_step3 > 0:
            logger.info("")
            logger.info("Step 3 containment results (%d pairs):", n_step3)
            for direction in (
                "a_equals_b", "a_in_b", "b_in_a",
                "overlap", "visual_only", "unknown",
            ):
                c = self.containment_direction_counts.get(direction, 0)
                if c > 0:
                    logger.info(
                        "  %-16s: %s  (of candidates with Step 3 run)",
                        direction, pct(c, n_step3),
                    )
            logger.info("  By tier: %s", dict(sorted(self.containment_tier_counts.items())))
        else:
            logger.info("")
            logger.info("Step 3 containment: not run in this pass.")

        logger.info("-" * 60)
