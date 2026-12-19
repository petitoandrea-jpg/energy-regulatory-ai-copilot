# Changelog

## Unreleased

### Fixed
- `classify_arera_band` now treats Easter Monday (computed from the Easter date) as a holiday, in line
  with the corpus; added tests for 2025 and 2026.
- Band weights are validated (missing keys, negative values, sum different from 1).

### Added
- Guardrail: numbers (hours, percentages, amounts) in an answer must appear in the retrieved evidence.
- Guardrail: questions that mention names, acronyms or years absent from the evidence now abstain.
- Tests simulating a faulty LLM (invented numbers, citations to unretrieved chunks, no citations).
- Two harder evaluation sets (`golden_qa_hard.json`, `golden_qa_holdout.json`), reported but not gated.
- Optional `sentence-transformers` embeddings (`pip install -e ".[st]"`).
- Optional `INGEST_API_KEY` (header `X-API-Key`) and configurable `CORS_ALLOW_ORIGINS`.
- `docs/SOURCES.md` and a Known limitations section in the README.

### Changed
- Corpus fact-check against ARERA/GME/ACER sources: legal basis of the PUN Index GME corrected, capacity-market
  hours figure flagged as unverified; status of each document recorded in `docs/SOURCES.md`.
- The default embedder is described as what it is: a hashed lexical embedder (alias kept).
- Wording no longer claims production readiness or zero hallucinations.
- Default band weights renamed `DEFAULT_PORTFOLIO_WEIGHTS` (alias kept): they are an assumed profile.
