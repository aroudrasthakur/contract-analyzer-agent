# Contract analysis

Terminal application that reads a contract PDF, reviews it against a fixed rulebook, and writes an evidence-grounded report. Orchestration is LangGraph (Python 3.12). There is no web UI.

Implementation detail for contributors and coding agents is in [`agents.md`](agents.md).

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The CLI loads that file on startup. Variables already set in the shell win.

## Run

```powershell
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --company-policy C:\path\to\policy.yaml
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --format json
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --non-interactive
.\.venv\Scripts\python -m contract_analysis resume ANALYSIS_ID
.\.venv\Scripts\python -m contract_analysis status ANALYSIS_ID
.\.venv\Scripts\python -m contract_analysis metrics ANALYSIS_ID
```

A new `analyze` starts a fresh checkpoint for that analysis id (`--fresh` is the default). Pass `--no-fresh` only when you intend to continue an existing thread.

The contract text is sent to the configured OpenAI chat and embedding models. Startup prints that notice on stderr. Optional LangSmith tracing is off unless `LANGSMITH_TRACING=true`. `CONTRACT_ANALYSIS_TRACE_CONTENT=true` also sends contract text to LangSmith and prints a warning.

Runtime files (checkpoints, JSONL trace) go under `.runtime/` and are gitignored.

## What one run does

1. Parse the PDF with PyMuPDF (no OCR) and split it into clause chunks.
2. Build an in-memory hybrid index (BM25 + embeddings).
3. Planning agent classifies the contract, assigns rules, tags clauses, and emits specialist tasks. Deterministic repair fills gaps before validation.
4. Specialists run in parallel (financial, obligations, legal risk, lifecycle, completeness). They may search and use the calculator.
5. Coverage and citation checks run in code. The verification agent reviews findings one at a time.
6. If something is still ambiguous, the process stops for a terminal decision. `resume` continues from the SQLite checkpoint.
7. The report is printed as text or JSON. Status is `COMPLETE`, `COMPLETE_WITH_UNRESOLVED_ISSUES`, `PARTIAL`, or `FAILED`.

`PARTIAL` means a real budget or failure stop, or incomplete rule coverage. Asking for human review does not by itself keep the report partial after you answer.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

Tests use fictional clause strings and mocked model calls. Do not add real contract PDFs to the repo.
