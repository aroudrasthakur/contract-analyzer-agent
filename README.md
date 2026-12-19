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

Pass `--analysis-id` to choose the identifier. The CLI does not overwrite an existing analysis.

`--non-interactive` preserves the checkpoint when human review is required, prints the analysis id and pending review items, and does not resume or treat the run as complete.

The full extracted contract text is sent to the configured OpenAI model. Startup prints that notice on stderr. Optional LangSmith tracing is off unless `LANGSMITH_TRACING=true`. `CONTRACT_ANALYSIS_TRACE_CONTENT=true` also sends contract text to LangSmith and prints a warning.

Runtime files (v2 checkpoints in `{stem}.v2.sqlite`, JSONL trace) go under `.runtime/` and are gitignored.

## What one run does

1. Parse the PDF with PyMuPDF (no OCR). Pages that cannot be read stay flagged.
2. If the contract does not fit the configured model's usable context, the run stops with an unsupported-input failure. Text is not truncated.
3. One review agent examines the full document against the 27-rule book and any supplied company policy. It may use the calculator, page lookup, and exact text lookup.
4. Citation and coverage checks run in code. The same reviewer investigates remaining issues when needed.
5. If a material ambiguity remains, the process stops for a terminal decision. `resume` continues from the SQLite checkpoint.
6. The report is printed as text or JSON. Status is `COMPLETE`, `COMPLETE_WITH_UNRESOLVED_ISSUES`, `PARTIAL`, or `FAILED`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

Tests use fictional clause strings and mocked model calls. Do not add real contract PDFs to the repo.
