# slide-rag

End-to-end local RAG system over real-world PowerPoint presentations
(`Forceless/Zenodo10K` — ~10,448 `.pptx` files crawled from Zenodo),
with an optional **semantic near-duplicate deduplication pipeline**
(Steps 1–5) that runs at ingest time and modifies the Qdrant index
in-place.

All components run fully offline after the initial dataset download.

---

## Stack

| Layer | Tool |
|---|---|
| Data source | `Forceless/Zenodo10K` (HF streaming, metadata + Zenodo download) |
| Document parsing | `python-pptx` (text extraction) + LibreOffice → PDF → PyMuPDF (per-slide PNG) |
| Chunking | 1 slide = 1 chunk (no recursive splitting) |
| Text embedding | `nomic-embed-text-v1.5` via Ollama (768-dim) |
| Image embedding | CLIP ViT-B/32 local inference (512-dim) |
| NLI model (dedup) | `cross-encoder/nli-deberta-v3-large` via sentence-transformers (CPU) |
| Vector store | Qdrant v1.18.0 (local Docker, persistent on-disk) |
| Representation | Late fusion — named vectors `"text"` + `"image"` per point |
| Retrieval | Qdrant cosine ANN on `"text"` named vector, top-k=10 |
| LLM | Mistral 7B via Ollama |

---

## Deduplication pipeline (Steps 1–5)

Activated by passing `--dedup` to `scripts/ingest.py`. Processes every
pair of **adjacent slides** within the same deck at ingest time.
No changes to Qdrant infrastructure — same named-vector schema, same
HNSW index, only point count differs.

### Architecture: gate2-primary + gate1-as-feature

```
Compute ALL signals once per pair
    │
    ▼
Gate 2 — primary filter (text cosine + image cosine ≥ threshold)
    │ fail → index slide as-is (no merge)
    │ pass → candidate pair
    ▼
Gate 1 signals → merge_type classifier
    │  sha256_exact=True              → exact_duplicate
    │  phash_low AND jaccard_high     → structural_incremental
    │  only cosine high               → semantic_incremental
    ▼
Step 3 — containment check (3 tiers)
    │  Tier 1 exact_duplicate  : direction = a_equals_b, conf = 1.0 (no model)
    │  Tier 2 structural       : LCS / difflib at sentence level
    │  Tier 3 semantic         : NLI DeBERTa entailment pairwise (CPU)
    │         both_text_empty  : visual_only (skip NLI, use image_cosine)
    ▼
Step 4+5 — extractive merge → re-embed → upsert → delete sources
    │  absorb  (a_equals_b / a_in_b / b_in_a / visual_only)
    │         → keep the "larger" side as-is
    │  union   (overlap)
    │         → B + unique sentences from A
    │           (difflib for structural, NLI for semantic)
    ▼
Chain carry-forward: merged point becomes input for next pair in chain
    → long build-up sequences collapse into a single point
```

### Output files (written to `data/`)

| File | Contents |
|---|---|
| `dedup_pairs_report.csv` | One row per adjacent pair: all gate signals, merge_type, containment direction + coverage ratios |
| `dedup_merge_log.csv` | One row per merge action: source chunk IDs, strategy, sentence counts, text preview |

---

## Requirements

- Docker (for Qdrant)
- [Ollama](https://ollama.com) with `nomic-embed-text` and `mistral` pulled
- **LibreOffice** on `PATH` (`libreoffice` / `soffice`)
- Python 3.10+
- `torch` with CUDA recommended (CLIP runs on GPU; NLI model runs on CPU to avoid VRAM conflict)
- HuggingFace account + read token (free) for dataset streaming

```bash
pip install -r requirements.txt

# torch: install separately for your backend
# CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121
# CPU-only:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Quick start

```bash
# 1. Start Qdrant
mkdir -p ./data/qdrant_storage ./data/qdrant_snapshots
sudo chown -R 1000:1000 ./data/qdrant_storage ./data/qdrant_snapshots
docker compose up -d

# 2. Pull models
ollama pull nomic-embed-text
ollama pull mistral

# 3. Set HuggingFace token
export HF_TOKEN=hf_your_token_here

# 4a. Baseline ingest (no dedup — reference measurement)
python scripts/ingest.py --max-decks 50 --recreate

# 4b. Dedup ingest (Steps 1–5 active)
python scripts/ingest.py --max-decks 50 --dedup --recreate

# 5. Query
python scripts/query.py --question "What is the main finding?"

# 6. Interactive chat
python scripts/chat.py
```

---

## Running on the full dataset

Set `MAX_DECKS = None` in `configs/settings.py`, or simply omit `--max-decks`:

```bash
# Baseline (no dedup)
nohup python scripts/ingest.py --recreate > logs/ingest_baseline.log 2>&1 &

# With dedup
nohup python scripts/ingest.py --dedup --recreate > logs/ingest_dedup.log 2>&1 &
```

At ~355 ms/chunk and ~23 slides/deck on average, the full 10,448-deck
corpus is estimated to take **40–80 hours** depending on hardware.
Use `screen` or `tmux` instead of `nohup` if you want to monitor progress.

### Measuring storage size and ingestion time

`scripts/ingest.py` prints a report at the end of every run covering:

- total slide-chunks upserted and wall-clock time
- average time per slide-chunk
- Qdrant `points_count` (before and after Step 4 merge when `--dedup` is set)
- on-disk size of `data/raw_pptx/` and `data/rendered_slides/`

To check Qdrant index disk usage directly from the filesystem
(since `disk_data_size_bytes` is not exposed by the REST API in v1.18):

```bash
du -sh ./data/qdrant_storage/
```

To check point count at any time without re-ingesting:

```bash
python scripts/ingest.py --stats-only
```

To compare baseline vs dedup runs, record these numbers from each run:

| Metric | Baseline | With dedup |
|---|---|---|
| `points_count` | — | — |
| `Total wall-clock time` | — | — |
| `avg per slide-chunk` | — | — |
| `qdrant_storage` disk (du -sh) | — | — |

---

## Project layout

```
slide-rag/
├── configs/
│   └── settings.py              # all tuneable parameters
├── src/
│   ├── ingestion/
│   │   ├── loader.py            # stream Zenodo10K, download .pptx
│   │   ├── chunker.py           # 1 slide = 1 chunk: text + PNG render
│   │   └── embedder.py          # nomic (text) + CLIP (image) embeddings
│   ├── dedup/
│   │   ├── signals.py           # sha256, pHash, dHash, Jaccard, cosine
│   │   ├── gates.py             # gate2-primary + gate1-as-feature classifier
│   │   ├── containment.py       # Step 3: Tier 1/2/3 containment check
│   │   ├── merger.py            # Step 4+5: extractive merge + Qdrant ops
│   │   └── report.py            # CSV writers + summary logger
│   ├── retrieval/
│   │   └── retriever.py         # Qdrant ANN on "text" named vector
│   ├── generation/
│   │   └── generator.py         # Ollama Mistral + context prompt
│   └── utils/
│       ├── qdrant_client.py     # collection with named vectors text+image
│       └── logger.py
├── scripts/
│   ├── ingest.py                # CLI: full pipeline, --dedup flag
│   ├── query.py                 # CLI: single question
│   └── chat.py                  # CLI: interactive loop
├── data/                        # gitignored
│   ├── raw_pptx/                # downloaded .pptx files
│   ├── rendered_slides/         # per-slide PNG renders (scratch)
│   ├── qdrant_storage/          # Qdrant persistent index
│   ├── qdrant_snapshots/
│   ├── dedup_pairs_report.csv   # gate + containment scores (--dedup)
│   └── dedup_merge_log.csv      # merge action log (--dedup)
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Configuration

All parameters in `configs/settings.py`. Key knobs:

**Ingestion**

| Parameter | Default | Notes |
|---|---|---|
| `MAX_DECKS` | `30` | `None` = full 10,448 decks |
| `MAX_PPTX_SIZE_MB` | `30` | skip files larger than this |
| `RENDER_DPI` | `100` | PNG rasterization resolution |
| `EMBED_MODEL` | `nomic-embed-text` | must match ingestion and query |
| `CLIP_MODEL_NAME` | `ViT-B-32` | sized for 4 GB VRAM |
| `COLLECTION_NAME` | `slides_baseline` | Qdrant collection name |
| `TOP_K` | `10` | chunks returned per query |
| `LLM_MODEL` | `mistral` | Ollama model tag |

**Deduplication (Step 1–5)**

| Parameter | Default | Notes |
|---|---|---|
| `DEDUP_TEXT_COSINE_THRESHOLD` | `0.85` | Gate 2 primary filter — text |
| `DEDUP_IMAGE_COSINE_THRESHOLD` | `0.85` | Gate 2 primary filter — image |
| `DEDUP_PHASH_HAMMING_THRESHOLD` | `10` | Gate 1 → structural classifier |
| `DEDUP_JACCARD_THRESHOLD` | `0.40` | Gate 1 → structural classifier |
| `DEDUP_CONTAINMENT_COVERAGE_MIN_DIFF` | `0.25` | Tier 2/3: min coverage diff for clear direction |
| `DEDUP_NLI_ENTAILMENT_THRESHOLD` | `0.70` | Tier 3: NLI score to count sentence as covered |
| `DEDUP_NLI_MODEL` | `cross-encoder/nli-deberta-v3-large` | lazy-loaded on first semantic pair |
| `DEDUP_UNION_LEX_THRESHOLD` | `0.85` | SequenceMatcher ratio for structural union |

---

## Resetting

```bash
# Reset Qdrant only
docker compose down
rm -rf ./data/qdrant_storage ./data/qdrant_snapshots
mkdir -p ./data/qdrant_storage ./data/qdrant_snapshots
docker compose up -d

# Re-ingest without re-downloading
python scripts/ingest.py --recreate --max-decks 50

# Full reset including downloaded files and renders
rm -rf ./data/raw_pptx ./data/rendered_slides
```

---

## Version compatibility

| Component | Version |
|---|---|
| Qdrant Docker image | `qdrant/qdrant:v1.18.0` |
| qdrant-client (Python) | `>=1.18.0` |
| Python | `3.10+` |
