# Contract analysis

Application that reads a contract PDF, reviews it against a fixed 31-rule book, and writes an evidence-grounded report. Orchestration is LangGraph (Python 3.12). The same workflow is available from the terminal and from a local web workspace.

This is a review aid. It is not legal advice, and it does not replace attorney review.

Implementation detail for contributors and coding agents is in [`agents.md`](agents.md). Other documentation is indexed in [`docs/README.md`](docs/README.md).

## Setup

Python 3.12 and Node.js are required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The CLI and API load that file on startup. Variables already set in the shell win.

Frontend setup:

```powershell
cd web
npm install
```

## Run

### Web workspace

Start the API and the frontend in separate terminals:

```powershell
.\.venv\Scripts\python -m contract_analysis.api
```

```powershell
cd web
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. Uploaded PDFs and checkpoints stay under `.runtime/`.

The workspace can start a review, show findings and cited PDF evidence, collect human decisions, cancel an unfinished run, and delete a finished run. PDF uploads are limited to 40 MB. An optional company-policy YAML upload is limited to 1 MB.

### Terminal

```powershell
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --company-policy C:\path\to\policy.yaml
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --format json
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --non-interactive
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --output C:\path\to\report.txt
.\.venv\Scripts\python -m contract_analysis resume ANALYSIS_ID
.\.venv\Scripts\python -m contract_analysis status ANALYSIS_ID
.\.venv\Scripts\python -m contract_analysis metrics ANALYSIS_ID
```

Pass `--analysis-id` to choose the identifier. The CLI does not overwrite an existing analysis.

`--non-interactive` preserves the checkpoint when human review is required, prints the analysis id and pending review items, and does not resume or treat the run as complete.

Company-policy files are optional. The YAML format is described in [`docs/company-policy.md`](docs/company-policy.md).

The full extracted contract text is sent to the configured OpenAI model. Startup prints that notice on stderr. Optional LangSmith tracing is off unless `LANGSMITH_TRACING=true`. `CONTRACT_ANALYSIS_TRACE_CONTENT=true` also sends contract text to LangSmith and prints a warning.

Runtime files (v2 checkpoints in `{stem}.v2.sqlite`, JSONL trace) go under `.runtime/` and are gitignored.

## What one run does

1. Parse the PDF with PyMuPDF (no OCR). Pages that cannot be read stay flagged.
2. If the contract does not fit the configured model's usable context, the run stops with an unsupported-input failure. Text is not truncated.
3. One review agent examines the full document against the 31-rule book and any supplied company policy. It may use the calculator, page lookup, and exact text lookup.
4. Citation and coverage checks run in code. The same reviewer investigates remaining issues when needed. The same structured-output or validation error is repaired at most twice; a third identical failure marks the run incomplete.
5. If a material ambiguity remains, the process stops for a human decision. Terminal `resume` or the web review form continues from the SQLite checkpoint. Decision types are described in [`docs/human-review.md`](docs/human-review.md).
6. The report is assembled in code. One presentation call may rewrite the executive summary from the finished findings. If that call fails or returns empty text, the deterministic summary is kept. Findings and human decisions are unchanged. The report is printed as text or JSON, or shown in the web workspace. Status is `COMPLETE`, `COMPLETE_WITH_UNRESOLVED_ISSUES`, `PARTIAL`, or `FAILED`.

## Configuration

| Variable | Required | Default |
|----------|----------|---------|
| `OPENAI_API_KEY` | yes | — |
| `CONTRACT_ANALYSIS_MODEL` | no | `gpt-5.4-mini` |
| `CONTRACT_ANALYSIS_SUMMARY_MODEL` | no | `gpt-4.1-mini` |
| `CONTRACT_ANALYSIS_REASONING_EFFORT` | no | `low` |
| `CONTRACT_ANALYSIS_DB_PATH` | no | `.runtime/checkpoints.sqlite` |
| `CONTRACT_ANALYSIS_LOG_PATH` | no | `.runtime/trace.jsonl` |
| `LANGSMITH_TRACING` | no | off |
| `LANGSMITH_API_KEY` | only if tracing | — |
| `LANGSMITH_PROJECT` | no | `contract-analysis` |
| `LANGSMITH_ENDPOINT` | no | `https://api.smith.langchain.com` |
| `CONTRACT_ANALYSIS_TRACE_CONTENT` | no | `false` |
| `CONTRACT_ANALYSIS_LANGGRAPH_RECURSION_LIMIT` | no | `50` |
| `CONTRACT_ANALYSIS_LLM_REQUEST_TIMEOUT_SECONDS` | no | `300` |
| `CONTRACT_ANALYSIS_CORS_ORIGINS` | no | local Vite origins |

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
cd web
npm test
```

Tests use fictional clause strings and mocked model calls. Do not add real contract PDFs to the repo.

## Documentation

| Document | Audience |
|----------|----------|
| [`agents.md`](agents.md) | Contributors and coding agents |
| [`docs/human-review.md`](docs/human-review.md) | Human-review decisions and resume behavior |
| [`docs/validation-architecture.md`](docs/validation-architecture.md) | Schema, business, citation, and repair checks |
| [`docs/company-policy.md`](docs/company-policy.md) | Optional company-policy YAML |
| [`docs/api.md`](docs/api.md) | Local FastAPI endpoints |
| [`evals/evals.md`](evals/evals.md) | Evaluation procedure and measured results |
| [`SECURITY.md`](SECURITY.md) | Confidentiality, secrets, and local runtime data |
| [`LICENSE`](LICENSE) | MIT license |

## Limitations

- Live analysis requires a user-supplied PDF and a valid `OPENAI_API_KEY`.
- OCR for scanned PDFs is not implemented.
- Oversized contracts fail explicitly; there is no retrieval fallback.
- The local API has no authentication. Bind it to localhost only.
- LangSmith export is optional.

## License

This project is licensed under the [MIT License](LICENSE).
