# Local API

The FastAPI process serves the React workspace. Start it with:

```powershell
.\.venv\Scripts\python -m contract_analysis.api
```

It listens on `127.0.0.1:8000`. There is no authentication. Keep it on localhost.

OpenAPI docs are disabled. CORS defaults to the Vite origins `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, and `http://127.0.0.1:4173`. Override with `CONTRACT_ANALYSIS_CORS_ORIGINS`.

Uploaded PDFs, optional policy files, and checkpoints stay under `.runtime/`. Clients upload file bytes. They do not pass filesystem paths.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/api/health` | Liveness check. |
| `GET` | `/api/settings` | Configured review model, reasoning effort, recursion limit, request timeout, and redacted tracing settings. |
| `GET` | `/api/analyses` | Analysis history. |
| `POST` | `/api/analyses` | Start a review. Multipart fields: `contract` (PDF), optional `company_policy` (YAML), optional `analysis_id`. |
| `GET` | `/api/analyses/{analysis_id}` | Current serialized review state. |
| `GET` | `/api/analyses/{analysis_id}/events` | Server-sent activity stream. |
| `GET` | `/api/analyses/{analysis_id}/document` | Original uploaded PDF. |
| `GET` | `/api/analyses/{analysis_id}/findings` | Findings for the analysis. |
| `GET` | `/api/analyses/{analysis_id}/review` | Pending human-review items. |
| `POST` | `/api/analyses/{analysis_id}/resume` | Submit human decisions and resume the checkpointed graph. |
| `POST` | `/api/analyses/{analysis_id}/cancel` | Stop an unfinished run and mark it incomplete. |
| `DELETE` | `/api/analyses/{analysis_id}` | Delete a completed, incomplete, or failed run, including uploaded files and checkpoints. |
| `GET` | `/api/analyses/{analysis_id}/report` | Finished report. `format=json` (default) or `format=text`. |
| `GET` | `/api/analyses/{analysis_id}/metrics` | Execution metrics. |

## Create and resume

`POST /api/analyses` rejects non-PDF uploads, empty files, files larger than 40 MB, and policy files larger than 1 MB. An existing analysis identifier returns `409`. Resume is serialized per analysis id and uses LangGraph `Command(resume=...)`.

Resume requires one decision for every pending review item. Each decision includes `review_id`, `decision_type`, `justification`, and `reviewer`. `ACCEPT_INTERPRETATION` and `PROVIDE_INTERPRETATION` also require `selected_interpretation` and a non-blank justification. `LEAVE_UNRESOLVED` may send an empty justification. Decision types are `ACCEPT_INTERPRETATION`, `PROVIDE_INTERPRETATION`, and `LEAVE_UNRESOLVED`. See [human-review.md](human-review.md).

## Cancel and delete

Cancel is allowed only while a run is unfinished (`IN_PROGRESS` or `AWAITING_HUMAN`). The run becomes `INCOMPLETE`.

Delete is allowed only after a run has ended (`COMPLETE`, `INCOMPLETE`, or `FAILED`). Cancel an unfinished run before deleting it. Delete removes the checkpoint thread, resume lock, uploaded files, and in-memory job record.

## Report availability

`GET /api/analyses/{analysis_id}/report` returns `409` until a report exists. A cancelled or failed run may still have a report that records the incomplete or failed status.
