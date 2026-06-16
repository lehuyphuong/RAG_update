"""
Ingestion pipeline: Zenodo10K .pptx decks -> per-slide chunks ->
(text + image) embeddings -> Qdrant.

Baseline behaviour (default, --dedup not set): 1 slide = 1 chunk, no
deduplication or merging. Every slide becomes one Qdrant point with two
named vectors ("text" from nomic-embed-text-v1.5, "image" from CLIP
ViT-B/32).

--dedup (Step 1+2 instrumentation): additionally evaluates the lexical
gate (Step 1: sha256/pHash/dHash/Jaccard) and semantic+visual gate
(Step 2: nomic/CLIP cosine) for every pair of ADJACENT slides within the
same deck, writing per-pair scores to configs.settings.DEDUP_REPORT_PATH
and logging a summary. Indexing itself is UNCHANGED -- every chunk still
becomes its own point, identical to the plain baseline. Step 3
(containment) and Step 4 (extractive merge) are not implemented yet; this
report is for choosing thresholds empirically before building them. See
src/dedup/__init__.py for full phase status.

The script reports, at the end of the run:
  - total decks / slides ingested
  - wall-clock time for the whole run, and a breakdown by stage
    (download+render, embed, upsert)
  - Qdrant collection stats (points_count, disk_data_size_bytes)
  - disk usage of the raw .pptx files and rendered PNGs (for reference)
  - (with --dedup) the Step 1+2 gate summary

These numbers are the reference point for later comparing against the
full dedup pipeline (Step 1-5): same dataset, same cap, same hardware ->
delta in vector count / disk size / ingest time directly attributable
to deduplication.

Usage:
    python scripts/ingest.py                     # MAX_DECKS from settings (default 30)
    python scripts/ingest.py --max-decks 50
    python scripts/ingest.py --recreate           # drop + rebuild collection
    python scripts/ingest.py --stats-only         # print collection stats and exit
    python scripts/ingest.py --dedup              # also run Step 1+2 gate analysis
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client.http.models import PointStruct

from configs.settings import (
    COLLECTION_NAME,
    DEDUP_MERGE_LOG_PATH,
    DEDUP_REPORT_PATH,
    IMAGE_VECTOR_NAME,
    RAW_PPTX_DIR,
    RENDER_DIR,
    TEXT_VECTOR_NAME,
    UPSERT_BATCH_SIZE,
)
from src.dedup.gates import compute_signals, evaluate_pair
from src.dedup.containment import check_containment
from src.dedup.merger import merge_candidates
from src.dedup.report import DedupReportWriter, DedupSummary
from src.ingestion.chunker import chunk_decks
from src.ingestion.embedder import embed_chunks_batched
from src.ingestion.loader import stream_decks
from src.utils.logger import configure_logging
from src.utils.qdrant_client import collection_stats, ensure_collection, get_client

logger = logging.getLogger(__name__)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} PB"


def ingest(max_decks: int | None, recreate: bool, dedup: bool = False) -> None:
    t_total_start = time.perf_counter()

    ensure_collection(recreate=recreate)
    client = get_client()

    decks = stream_decks(max_decks=max_decks)
    chunks = chunk_decks(decks)
    embedded = embed_chunks_batched(chunks)

    upsert_buffer: list[PointStruct] = []
    total_upserted = 0
    total_with_image = 0
    point_id = 0

    # --dedup: Step 1+2 instrumentation over adjacent slide pairs.
    # prev_signals holds the precomputed signals of the previous chunk so
    # each chunk's signals are computed exactly once (it is reused as the
    # "b" side of pair (i-1, i) and the "a" side of pair (i, i+1)).
    report_writer = DedupReportWriter(DEDUP_REPORT_PATH) if dedup else None
    summary = DedupSummary() if dedup else None
    prev_signals = None
    # chunk_store: chunk_id => info needed by Step 4 merger
    # (built during the main loop, used after all points are upserted)
    chunk_store: dict = {}
    # candidate GateResults collected for Step 4 (populated after Step 3)
    candidate_results: list = []

    t_embed_upsert_start = time.perf_counter()

    for chunk, text_vector, image_vector, has_image in embedded:
        if dedup:
            sig = compute_signals(chunk, text_vector, image_vector, has_image)
            if (
                prev_signals is not None
                and prev_signals.deck_id == sig.deck_id
                and sig.slide_index == prev_signals.slide_index + 1
            ):
                result = evaluate_pair(prev_signals, sig)
                # Step 3: containment check for candidate pairs
                if result.candidate_pair:
                    containment = check_containment(
                        result,
                        text_a=prev_signals.text,
                        text_b=sig.text,
                    )
                    result.containment_direction = containment.containment_direction
                    result.containment_confidence = containment.containment_confidence
                    result.containment_r_a2b = containment.r_a2b
                    result.containment_r_b2a = containment.r_b2a
                    result.containment_n_sent_a = containment.n_sentences_a
                    result.containment_n_sent_b = containment.n_sentences_b
                    result.containment_tier = containment.tier
                report_writer.write(result)
                summary.add(result)
                if result.candidate_pair:
                    candidate_results.append(result)
            prev_signals = sig

        upsert_buffer.append(
            PointStruct(
                id=point_id,
                vector={
                    TEXT_VECTOR_NAME: text_vector,
                    IMAGE_VECTOR_NAME: image_vector,
                },
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "deck_id": chunk["deck_id"],
                    "deck_title": chunk["deck_title"],
                    "slide_index": chunk["slide_index"],
                    "text": chunk["text"],
                    "has_image": has_image,
                },
            )
        )

        # Build chunk_store entry for Step 4 (always, even without --dedup,
        # so the structure stays consistent; only used if dedup=True)
        if dedup:
            chunk_store[chunk["chunk_id"]] = {
                "text": chunk["text"],
                "image_path": chunk.get("image_path"),
                "deck_id": chunk["deck_id"],
                "deck_title": chunk["deck_title"],
                "slide_index": chunk["slide_index"],
                "point_id": point_id,
                "has_image": has_image,
                "image_vector": image_vector,
                "text_vector": text_vector,
            }

        point_id += 1
        if has_image:
            total_with_image += 1

        if len(upsert_buffer) >= UPSERT_BATCH_SIZE:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=upsert_buffer,
                wait=False,
            )
            total_upserted += len(upsert_buffer)
            upsert_buffer = []

            if total_upserted % 500 == 0:
                logger.info("Upserted %d points so far", total_upserted)

    if upsert_buffer:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=upsert_buffer,
            wait=True,
        )
        total_upserted += len(upsert_buffer)

    t_embed_upsert_end = time.perf_counter()
    t_total_end = time.perf_counter()

    # Report
    total_time_s = t_total_end - t_total_start
    embed_upsert_time_s = t_embed_upsert_end - t_embed_upsert_start

    stats = collection_stats()
    raw_pptx_size = _dir_size_bytes(RAW_PPTX_DIR)
    render_size = _dir_size_bytes(RENDER_DIR)

    logger.info("=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("=" * 60)
    logger.info("Total slide-chunks (points) upserted : %d", total_upserted)
    logger.info("  of which with rendered image        : %d", total_with_image)
    logger.info("Total wall-clock time                 : %.1f s", total_time_s)
    logger.info("  embed + upsert stage                : %.1f s", embed_upsert_time_s)
    if total_upserted > 0:
        logger.info(
            "  avg per slide-chunk                  : %.1f ms",
            (total_time_s / total_upserted) * 1000,
        )
    logger.info("-" * 60)
    logger.info("Qdrant collection stats (%s):", COLLECTION_NAME)
    for k, v in stats.items():
        logger.info("  %-24s: %s", k, v)
    if stats.get("disk_data_size_bytes") is not None:
        logger.info(
            "  %-24s: %s",
            "disk_data_size (human)",
            _human_bytes(stats["disk_data_size_bytes"]),
        )
    logger.info("-" * 60)
    logger.info("On-disk auxiliary data (not part of Qdrant index):")
    logger.info("  raw .pptx files (%s)      : %s", RAW_PPTX_DIR, _human_bytes(raw_pptx_size))
    logger.info("  rendered slide PNGs (%s)  : %s", RENDER_DIR, _human_bytes(render_size))
    logger.info("=" * 60)

    if dedup:
        report_writer.close()
        summary.log_summary()
        logger.info("Dedup pair report written to: %s", DEDUP_REPORT_PATH)

        # Step 4: extractive merge
        if candidate_results:
            logger.info(
                "Step 4: running extractive merge on %d candidate pairs...",
                len(candidate_results),
            )
            t_merge_start = time.perf_counter()
            actions = merge_candidates(candidate_results, chunk_store, client)
            t_merge_end = time.perf_counter()
            n_merged = len(actions)
            n_absorb = sum(1 for a in actions if a.merge_strategy == "absorb")
            n_union = sum(1 for a in actions if a.merge_strategy == "union")
            logger.info(
                "Step 4 complete: %d merges in %.1fs "
                "(%d absorb, %d union) — merge log: %s",
                n_merged,
                t_merge_end - t_merge_start,
                n_absorb,
                n_union,
                DEDUP_MERGE_LOG_PATH,
            )
            # Refresh stats after merge (points deleted + new points added)
            stats = collection_stats()
        else:
            logger.info("Step 4: no candidate pairs to merge.")


def main() -> None:
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Ingest Zenodo10K .pptx decks into Qdrant (slide-rag baseline)."
    )
    parser.add_argument(
        "--max-decks",
        type=int,
        default=None,
        help="Cap the number of decks to ingest (default: settings.MAX_DECKS).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Print collection stats and exit without ingesting.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help=(
            "Also run Step 1+2 gate analysis (lexical + semantic/visual) "
            "on adjacent slide pairs and write a CSV report. Does not "
            "change what gets indexed -- see configs.settings for details."
        ),
    )
    args = parser.parse_args()

    if args.stats_only:
        stats = collection_stats()
        for k, v in stats.items():
            print(f"{k}: {v}")
        return

    from configs.settings import MAX_DECKS

    max_decks = args.max_decks if args.max_decks is not None else MAX_DECKS

    ingest(max_decks=max_decks, recreate=args.recreate, dedup=args.dedup)


if __name__ == "__main__":
    main()
