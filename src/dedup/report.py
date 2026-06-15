"""
CSV report writer and summary statistics for the Step 1+2 dedup gate
pass (see src.dedup package docstring for phase status).

DedupReportWriter writes one row per evaluated adjacent slide pair --
this is the artifact for empirically choosing thresholds
(DEDUP_PHASH_HAMMING_THRESHOLD, DEDUP_JACCARD_THRESHOLD,
DEDUP_TEXT_COSINE_THRESHOLD, DEDUP_IMAGE_COSINE_THRESHOLD,
DEDUP_GATE1_LOGIC) before Step 3/4 are implemented: load the CSV and
inspect the score distributions (e.g. "what jaccard/cosine values do
visually-confirmed incremental-duplicate pairs actually have?").

DedupSummary accumulates pass/fail counts and logs a one-screen summary
at the end of the ingestion run.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from src.dedup.gates import GateResult

logger = logging.getLogger(__name__)

_FIELDS = [
    "deck_id",
    "slide_index_a",
    "slide_index_b",
    "chunk_id_a",
    "chunk_id_b",
    "sha256_exact",
    "phash_hamming",
    "dhash_hamming",
    "jaccard",
    "gate1_and",
    "gate1_or",
    "gate1_pass",
    "text_cosine",
    "image_cosine",
    "gate2_pass",
    "candidate_pair",
]


class DedupReportWriter:
    """Writes one CSV row per evaluated adjacent slide pair.

    The file is overwritten at the start of each run (mode "w") --
    the report reflects only the decks processed in the current run.
    """

    def __init__(self, path: Path):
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
    """Accumulates pass/fail counts across all evaluated adjacent pairs."""

    def __init__(self) -> None:
        self.total_pairs = 0
        self.sha256_exact = 0
        self.gate1_and = 0
        self.gate1_or = 0
        self.gate1_pass = 0
        self.gate2_pass_given_gate1 = 0
        self.candidate_pairs = 0

    def add(self, result: GateResult) -> None:
        self.total_pairs += 1
        if result.sha256_exact:
            self.sha256_exact += 1
        if result.gate1_and:
            self.gate1_and += 1
        if result.gate1_or:
            self.gate1_or += 1
        if result.gate1_pass:
            self.gate1_pass += 1
            if result.gate2_pass:
                self.gate2_pass_given_gate1 += 1
        if result.candidate_pair:
            self.candidate_pairs += 1

    def log_summary(self) -> None:
        n = self.total_pairs
        if n == 0:
            logger.info("Dedup: no adjacent slide pairs evaluated (decks with <2 slides only?).")
            return

        def pct_of_total(x: int) -> str:
            return f"{x}/{n} ({100 * x / n:.1f}%)"

        def pct_of(x: int, total: int) -> str:
            if total == 0:
                return "n/a (0 pairs passed gate1)"
            return f"{x}/{total} ({100 * x / total:.1f}%)"

        logger.info("-" * 60)
        logger.info("DEDUP GATE SUMMARY (Step 1 + 2 -- instrumentation only)")
        logger.info("-" * 60)
        logger.info("Adjacent slide pairs evaluated     : %d", n)
        logger.info("  sha256 exact match               : %s", pct_of_total(self.sha256_exact))
        logger.info("  gate1 pass (AND logic)            : %s", pct_of_total(self.gate1_and))
        logger.info("  gate1 pass (OR logic)             : %s", pct_of_total(self.gate1_or))
        logger.info("  gate1 pass (active logic)        : %s", pct_of_total(self.gate1_pass))
        logger.info(
            "    -> gate2 pass | gate1 passed   : %s",
            pct_of(self.gate2_pass_given_gate1, self.gate1_pass),
        )
        logger.info(
            "  candidate pairs (gate1 AND gate2): %s",
            pct_of_total(self.candidate_pairs),
        )
        logger.info(
            "  (these would proceed to Step 3 containment check -- not yet implemented)"
        )
        logger.info("-" * 60)
