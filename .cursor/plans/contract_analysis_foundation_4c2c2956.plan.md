---
name: Contract analysis foundation
overview: "Build only the shared foundation: dependency setup, validated Pydantic models, configuration, checkpoint-compatible LangGraph state with deterministic reducers, agents.md, .gitignore, and tests/core. Then install everything into a Python 3.12 virtual environment and run the tests."
todos:
  - id: env
    content: Create Python 3.12 venv, install deps, write pyproject.toml with resolved version ranges and .gitignore
    status: completed
  - id: models
    content: Implement core/models.py (enums, all spec models, extra shared models, validators)
    status: completed
  - id: config-ids
    content: Implement core/config.py (Settings, ExecutionLimits) and core/ids.py
    status: completed
  - id: state
    content: Implement core/reducers.py and core/state.py (AnalysisState, initial_state)
    status: completed
  - id: tests
    content: Write tests/core for models, config, ids, reducers, and SQLite checkpoint + Send fan-out
    status: completed
  - id: agentsmd
    content: Write agents.md with architecture, models, interfaces, ownership, guardrails, testing, DoD
    status: completed
  - id: verify
    content: Run pytest tests/core, scan for TODO/stubs, report results in chat
    status: completed
isProject: false
---

# Contract Analysis: Shared Foundation Plan

## Environment

- Create `.venv` with `py -3.12 -m venv .venv`. The default `python` on PATH is 3.11, so it can't be used.
- Install the latest compatible versions of: langgraph, langgraph-checkpoint-sqlite, langchain-core, langchain-openai, openai, pydantic>=2, pymupdf, rank-bm25, numpy, pyyaml, pytest, pytest-asyncio.
- Read the resolved versions with `pip list` and write bounded ranges (`>=installed,<next major`) into [pyproject.toml](pyproject.toml):
  - `requires-python = ">=3.12,<3.13"`
  - setuptools build backend
  - pytest config with `asyncio_mode = "auto"` and `testpaths = ["tests"]`
- [.gitignore](.gitignore) will cover `.venv/`, `.runtime/`, `__pycache__/`, `*.sqlite*`, `*.jsonl`, `.env`, `.pytest_cache/`, `*.egg-info/`, and user-supplied PDFs (`*.pdf`).

## Files to create (shared foundation only)

- `contract_analysis/__init__.py`
- `contract_analysis/core/__init__.py`: re-exports the public models, settings and state.
- `contract_analysis/core/models.py`: all section 3 models plus the enums.
- `contract_analysis/core/config.py`: `Settings` and `ExecutionLimits`.
- `contract_analysis/core/ids.py`: deterministic hashing and ID helpers.
- `contract_analysis/core/reducers.py`: pure, deterministic reducer functions.
- `contract_analysis/core/state.py`: `AnalysisState` TypedDict with Annotated reducers and `initial_state(...)`.
- `tests/core/test_models.py`, `test_config.py`, `test_ids.py`, `test_reducers.py`, `test_state_checkpoint.py`
- `agents.md`

No other package directories will be created. Ingestion, retrieval, rules, planning, the specialist agents, validation, human review, reporting, runtime and tools are all left to the other agents.

## models.py details

- All models use `ConfigDict(extra="forbid")`.
  - Value-like models (`SourceSpan`, `Evidence`, `Page`) are also `frozen=True`.
- Enums (`StrEnum`):
  - `ExtractionStatus`
  - `SpecialistRole`: FINANCIAL, OBLIGATIONS, LEGAL_RISK, LIFECYCLE, COMPLETENESS
  - `AgentRole`: the five specialist roles plus PLANNING and VERIFICATION
  - `ContractType`, `Confidence`, `FindingStatus`, `Severity`, `IssueType`, `Verdict`, `DecisionType`, `OverallStatus`
- Validators:
  - `document_id` must be a 64-character lowercase hex string. Pages must be one-based, contiguous, and match `page_count`.
  - `SourceSpan` and `Evidence` require `0 <= start < end` and `len(exact_quote) == end - start`. The quote must not be blank.
  - `ClauseChunk.page_numbers` must be sorted, unique, and consistent with `source_spans`.
  - `Finding` rules:
    - Status RISK_IDENTIFIED requires severity above NONE and at least one evidence item.
    - Statuses CLEAR, NOT_APPLICABLE and MISSING require severity NONE or LOW.
    - Evidence must belong to one document.
  - `HumanDecision`:
    - PROVIDE_INTERPRETATION requires `selected_interpretation`. LEAVE_UNRESOLVED forbids it.
    - `justification` and `reviewer` must not be blank.
    - `timestamp` must be timezone-aware.
  - `ExecutionBudget`: counters must be at least 0, and `termination_reason` is optional.
  - `AnalysisTask.agent_role` must be a `SpecialistRole`.
- Validating an `Evidence` quote against the actual page text is citation validation, which the validation agent owns. The models only enforce internal consistency.
- Additional shared models I'm adding because several modules need the same shape and the spec doesn't define them (open to change):
  - `CompanyPolicy`: `policy_id`, `name`, `category`, `assigned_agent`, `requirements`, `applicability_guidance`, `severity_if_unmet`. The state holds optional company policies, so a shared shape is needed.
  - `FindingRevision` and `FindingRecord` hold revision history: `finding_id`, `current_revision`, `current`, `history`.
  - `RuleCoverageEntry`: used in `ContractReport.rule_coverage`.
  - `RankedChunk`: `chunk`, `score`, `keyword_score`, `vector_score`, `rank`. Retrieval `search` returns this.
  - `SearchFilters`: `section_ids`, `page_numbers`, `rule_ids`, `agent_roles`.
  - `RiskAggregation`: overall level, counts by severity and by role, and the IDs of the top findings. This is what `aggregate_risks` returns.

## config.py

- `ExecutionLimits` uses the section 7 defaults:
  - Planning rounds: 1. Replanning rounds: 2. Verification rounds: 3.
  - Retrieval calls: 10 per task, 100 total.
  - LLM calls: 100. Tokens: 200000.
  - Concurrent LLM requests: 5. Consecutive no-progress rounds: 1.
  - Active processing time: 300 seconds. LangGraph recursion limit: 50.
  - All values are positive integers and can be overridden in code.
- `Settings.from_env(environ=os.environ)` reads the five environment variables and their defaults. A missing or blank `OPENAI_API_KEY` raises `ConfigurationError`.
  - The key is stored as `SecretStr`, so it never appears in repr or in JSON dumps.
  - `ensure_runtime_dirs()` creates the parent directories for the database and log paths.

## ids.py

- `sha256_bytes(data)` returns the `document_id`.
- `stable_id(prefix, *parts)` returns `prefix_` followed by 16 hex characters of SHA-256 over the NUL-joined parts. It's used for chunk, finding, task, issue and review IDs, so IDs are identical across repeated analyses.

## Reducers and state

```mermaid
flowchart LR
  branchA[SpecialistBranchA] -->|"findings update"| merge[merge_findings]
  branchB[SpecialistBranchB] -->|"findings update"| merge
  merge --> recs["dict finding_id to FindingRecord"]
```

- `merge_findings(existing: dict[str, FindingRecord], update)` accepts a `Finding`, a list of findings, or a dict of records. Behavior:
  - A new ID creates revision 1.
  - An identical payload changes nothing (idempotent).
  - A changed payload moves the previous current version into history and increments the revision number.
  - Updates within one batch are processed in sorted `(finding_id, task_id)` order, so the result is deterministic.
  - Parallel branches with different IDs never overwrite each other.
- `merge_by_key` is used for:
  - `validation_issues`, keyed by `issue_id`
  - `verification_results`, keyed by `finding_id` (the newest result wins)
  - `human_review_items`, keyed by `review_id`
  - `human_decisions`, keyed by `review_id`
  - `chunk_tags`, keyed by `chunk_id`
  - `rule_assignments`, keyed by `rule_id`
- `union_sorted` handles `completed_task_ids`. `append_unique` handles `errors`.
- `merge_budget` takes the field-wise max of the monotonic counters, merges `retrieval_calls_by_task` by per-key max, and keeps the first non-null `termination_reason`. This makes the merge commutative.
- `pending_tasks`, `plan`, `classification`, `iteration` and `final_report` are written only by sequential nodes, so they use last-write.
- `AnalysisState(TypedDict, total=False)` contains every field listed in section 4. Every value is a Pydantic model, a primitive, or a list or dict of those. There are no live clients, handles or indexes.

## Tests (inline fictional strings only, no files)

- Models:
  - Valid objects are accepted, and each validator rejects bad input.
  - Evidence offset and length checks work.
  - `Settings` never exposes the key in `repr` or `model_dump_json`.
- Config: defaults, environment overrides, missing key, and invalid paths and limits.
- IDs: same input gives the same ID, and different inputs give different IDs.
- Reducers: idempotency, revision history, order independence for disjoint updates, budget merge commutativity, and union and dedupe behavior.
- Checkpointing:
  - Round-trip a fully populated state through LangGraph's serializer.
  - Run a tiny real `StateGraph` that fans out with `Send` to three parallel nodes, using `SqliteSaver` in a temporary directory.
  - Check that all findings merge, that history persists, and that state reloads via `get_state`.
  - If LangGraph's msgpack deserializer needs an allowlist for the custom Pydantic types, configure it and document the setting in `agents.md`.

## agents.md

This is the only documentation file. It will cover:

- Objective and scope, including non-goals: no frontend, chatbot, sample documents or stubs.
- The full START-to-END LangGraph flow as a mermaid diagram.
- The technology stack and the pinned versions that were actually installed.
- Every shared model with its fields and invariants.
- Every runtime interface signature from section 6, plus the shared types (`RankedChunk`, `SearchFilters`, `RiskAggregation`, `CompanyPolicy`, and a `Runtime` dependency container contract owned by `runtime/`).
- The module ownership table and the rule that only the core owner edits `core/`.
- The parallel workflow, and agent responsibilities for all seven LLM roles.
- Security and evidence rules:
  - Contract text is untrusted data.
  - Logs carry no keys, contract text or personal information.
  - Every claim needs an exact-quote citation.
- Budget limits, and the rule that waiting for human review doesn't count toward active time.
- Human review and interrupt behavior.
- Testing requirements and the definition of done.

## Verification

- Run `.venv\Scripts\python -m pytest tests/core -q` and report the exact results in chat.
- Run a quick scan to confirm there are no TODO, NotImplementedError, or placeholder bodies in the created files.
