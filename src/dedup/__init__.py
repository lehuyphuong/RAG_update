"""
slide-rag deduplication pipeline.

Implementation status (see configs.settings for the full picture):

  Step 1 (lexical gate)   -- IMPLEMENTED (src.dedup.signals, src.dedup.gates)
  Step 2 (semantic gate)  -- IMPLEMENTED (src.dedup.signals, src.dedup.gates)
  Step 3 (NLI containment) -- NOT YET IMPLEMENTED
  Step 4 (extractive merge) -- NOT YET IMPLEMENTED
  Step 5 (index merged chunk) -- N/A until Step 4 exists

Steps 1+2 are wired into scripts/ingest.py via the --dedup flag as an
INSTRUMENTATION pass: for every pair of adjacent slides within the same
deck, gate scores are computed and written to a CSV report
(configs.settings.DEDUP_REPORT_PATH). Indexing itself is unchanged --
every chunk still becomes its own Qdrant point, identical to the plain
baseline. The report is the input for choosing thresholds empirically
before Step 3/4 are built.
"""
