# RAG Agent · Quality & Trust Evaluation

An extension of the original PDF retrieval project using Python, ChromaDB, Sentence Transformers and Gemini. The goal is to measure reliability, identify regressions and produce a repeatable trust report rather than assume an LLM's output is correct.

## What's new

- Citation-aware answer contract: each citation references a retrieved passage ID and an exact source quote. Invalid or missing citations are rejected; insufficient evidence returns a standard refusal.
- A 16-question synthetic benchmark (12 answerable, 4 unanswerable including a simulated injection).
- An offline lexical retriever/extractive answerer for repeatable tests without an API key, plus optional live Gemini and isolated semantic ChromaDB evaluation.
- Exact-match answer correctness, retrieval hit rate (all expected sources retrieved), citation grounding proxy, refusal rate, error count and median latency.
- Baseline versus candidate retrieval depth (top-1 vs top-3). Thresholds fail the run with a nonzero exit code.
- Pytest regression tests and a GitHub Actions workflow uploading Markdown/JSON trust reports.
- Original project history preserved in `README.original.md`.

The offline extractive fixture is **not a live LLM benchmark**. It validates the pipeline and test/release gate mechanics. Exact substring checks do not establish semantic entailment or security. Scores on sixteen deliberately constructed examples are not general accuracy claims. The corpus and gold cases are visible and designed for regression; use separate held-out data to evaluate real performance.

## Quick start: offline, no API key

On Windows PowerShell (after cloning or extracting the project):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m evals.run
python main.py --demo "What is the release check threshold?"
```

On Linux/macOS use `source .venv/bin/activate` instead of the activation command above.

Open `reports/trust-report.md` for the summary and `reports/trust-report.json` for individual results, expected answers, retrieved sources, citation quotes, latency and errors. The baseline is deliberately a comparison configuration, not a measurement of the old Gemini application.

To demonstrate a failing gate:
```bash
python -m evals.run --candidate-k 1 --out reports/failing-example
```
This writes the report and exits with status 1 by design. The default candidate is top-3; the default gate requires 90% answer/retrieval/citation rates, 100% refusal rate and no runtime errors.

## Live evaluation (opt-in, requires credentials and may incur API costs)

```bash
python -m pip install -r requirements.txt
```
Copy `.env.example` to `.env` privately, set your Gemini key and choose a model available to your account. Never commit or share the key.
```bash
python -m evals.run --backend gemini --retriever lexical --out reports/gemini
python -m evals.run --backend gemini --retriever semantic --out reports/gemini-semantic
```
Each run sends the synthetic corpus passages and questions to Gemini, using 16 baseline and 16 candidate calls at most. The embedding model may need downloading. The benchmark builds an isolated in-memory ChromaDB collection; it does not modify your actual PDF index. Use `--no-gate` for exploratory runs, not CI. Model availability, live scores and costs are not established by the offline tests.

## Ask questions of your existing PDFs

Place local PDFs in `data/documents/` and run `python -m src.ingest` on a fresh local vector database, then `python main.py "Your question"`. Existing ChromaDB and ingest scripts are preserved, and existing indexed documents can be queried as before. Each retrieved result is assigned a temporary passage ID; the display resolves the source filename. Citations are verified for exact quotes but not checked for claim entailment; inspect the result yourself. Never use sensitive documents with the live API unless allowed to send them to the provider.

## Architecture

```text
Question → retrieval (top-k) → identified passages → grounded generation
                                │                          │
                                └──────── exact quotes ─────┘
                                              ↓
                       validate response schema & citations
                                              ↓
                    compare with gold cases → metrics → quality gate
                                              ↓
                              JSON + Markdown trust artifact
```

## What the CI workflow proves

Tests and the offline benchmark run on push/pull request without an API key. CI reports are uploaded even when the gate fails. A repository owner must make the "test-and-evaluate" check required in GitHub branch protection to prevent merging on failure; the workflow alone does not enforce branch protection or deploy software. The workflow has not been run in GitHub until the project is uploaded.

## Interview discussion

Why use a small gold dataset instead of relying on an LLM judge? How can top-k improve recall but also introduce irrelevant evidence? Why should an invalid citation fail closed? How would you add held-out cases, multiple correct answers, semantic entailment scoring, repeated live runs, prompt-injection tests and a latency/cost budget? These are natural extensions, not implemented claims.
