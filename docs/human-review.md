# Human review

This document describes how a contract analysis pauses for a human judgment, what each decision type means, and how the graph continues after the person responds.

The review agent can recommend human review. Python and LangGraph decide whether the run actually pauses. A human interpretation is recorded beside the original contractual evidence. It is not treated as an amendment to the contract.

All paths below are relative to `contract_analysis/` unless noted.

## 1. Decision types

The system accepts three decision types. There is no separate reject type. Choosing a listed reading, supplying a different reading, or leaving the question open covers the available responses.

| Decision type | UI label | Meaning | `Finding.human_resolution` | `Finding.interpretation_status` |
|---------------|----------|---------|----------------------------|--------------------------------|
| `ACCEPT_INTERPRETATION` | Accept an interpretation | The reviewer adopts one of the listed alternative interpretations and explains why. | `ACCEPTED` | `RESOLVED` |
| `PROVIDE_INTERPRETATION` | Provide an interpretation | The listed options are set aside. The reviewer writes a different interpretation and explains why. | `PROVIDED` | `RESOLVED` |
| `LEAVE_UNRESOLVED` | Leave unresolved | The reviewer declines to choose a reading. The ambiguity stays in the report. | `UNRESOLVED` | `UNRESOLVED` |

`ACCEPT_INTERPRETATION` requires `selected_interpretation` to match one of the review item's `alternative_interpretations` exactly. `PROVIDE_INTERPRETATION` requires a non-blank `selected_interpretation` written by the reviewer. `LEAVE_UNRESOLVED` must not set `selected_interpretation`.

Accepting or providing an interpretation also requires a justification and a reviewer identifier. Leaving a question unresolved may omit the justification. Code then records `"Left unresolved for further clarification."`

## 2. How the model requests human review

The review agent does not call a human-review tool. It requests judgment through fields on the structured `StructuredReview` object in `agents/review_schemas.py`.

### Finding level

```json
{
  "finding_id": "termination_conflict",
  "status": "AMBIGUOUS",
  "severity": "MEDIUM",
  "confidence": "HIGH",
  "alternative_interpretations": [
    "30-day termination notice applies.",
    "90-day termination notice applies."
  ],
  "verification_status": "AMBIGUOUS",
  "human_review_question": "Which termination notice period governs?"
}
```

`status: AMBIGUOUS` marks the finding as open to more than one reading. `verification_status: AMBIGUOUS` records that semantic review has not settled the reading. `human_review_question` is the clarification the model wants a person to answer. `confidence: HIGH` can still appear on an ambiguous finding: the model can be confident that the language is ambiguous while remaining unsure which reading governs.

During materialization, `agents/review_parse.py` copies a non-blank `human_review_question` onto the finding's `missing_information` list. `human_review/prepare.py` later uses that text when it builds the clarification question.

### Verification level

```json
{
  "finding_id": "termination_conflict",
  "verdict": "AMBIGUOUS",
  "explanation": "Both interpretations are supported by contractual language.",
  "additional_evidence": []
}
```

`verdict: AMBIGUOUS` is stored in `verification_results`. It is independent of citation matching. A quote can match the original page text while the legal reading remains ambiguous.

### Review level

```json
{
  "review_status": "needs_human",
  "needs_additional_investigation": false,
  "needs_human_judgment": true,
  "human_review_questions": [
    "Which termination notice period governs?"
  ]
}
```

These are excerpts from the full required `StructuredReview` object. An initial review must still include classification, all 31 applicability rows, and all 31 outcome rows.

| Structured-output signal | Purpose |
|--------------------------|---------|
| `status: AMBIGUOUS` | Identifies an ambiguous finding |
| `verification_status: AMBIGUOUS` | Indicates unresolved semantic interpretation on the finding |
| `verdict: AMBIGUOUS` | Records the semantic verification outcome |
| `human_review_question` | Provides a specific clarification request |
| `needs_human_judgment: true` | Explicitly requests human intervention |
| `review_status: needs_human` | Signals that the overall review needs judgment |
| `human_review_questions` | Collects clarification questions for the turn |

`agents/reviewer.py` derives `needs_human_judgment` from several of these signals together:

- `draft.needs_human_judgment`
- any finding whose interpretation is still unresolved and whose classification is `AMBIGUOUS`
- any non-blank `human_review_questions`
- `review_status: needs_human`

The application therefore does not depend only on the model setting `needs_human_judgment` to true.

## 3. How Python decides to pause

After the review agent returns a valid structured review, `validate_review` runs deterministic citation, coverage, arithmetic, verification, and rule-consistency checks. `_choose_validate_route` in `graph/nodes.py` then chooses the next node.

```mermaid
flowchart TD
  llm[LLM structured response] --> inspect[Inspect findings and review flags]
  inspect --> validate[validate_review]
  validate --> correctable{Correctable issues remain?}
  correctable -->|Yes| review[review_agent]
  correctable -->|No| human{Human judgment required?}
  human -->|Yes| prepare[prepare_human_review]
  human -->|No| report[generate_report]
```

Correctable issues return to `review_agent` first. Human review is considered after those issues are cleared.

Human review is required when any of the following is true:

- `pending_review_items` already finds an undecided review item
- the review-agent context still has `needs_human_judgment`
- a validation issue has `requires_human_review` or a human issue type (`AMBIGUITY`, `UNSUPPORTED_INPUT`, `EXTRACTION_FAILURE`)

`human_review/prepare.py` then decides which findings actually become review items. A finding is skipped when `human_resolution` is already `ACCEPTED`, `PROVIDED`, or `UNRESOLVED`. Human escalation uses `interpretation_status` and `human_resolution`. A material `AMBIGUOUS` finding with unresolved interpretation, conflicting evidence at material severity, a missing provision with missing information, or a high or critical unverified finding can still open a review item. A `SUPPORTED` verification verdict does not keep an unresolved ambiguity out of human review. Low-severity ambiguities without conflicting evidence and without two interpretations plus consequences are treated as minor and stay out of human review.

When `prepare_human_review` creates items, related findings receive `human_resolution: PENDING`.

Unreadable or partial PDF pages can also produce an extraction review item, because absence of a provision cannot be treated as established on those pages.

## 4. How human review starts

Suppose the review agent finds conflicting termination notice periods of 30 and 90 days.

`prepare_human_review` calls `prepare_review_items`. Python builds a `ReviewPackage` in `human_review/package.py` and stores a frozen `HumanReviewItem` with:

- a stable `review_id`
- related finding and rule identifiers
- the finding title and explanation
- original quotations, page numbers, and section identifiers
- severity and confidence
- alternative interpretations and their consequences
- the clarification question
- investigations already performed

Related packages that share findings, rules, or evidence are clustered so one question covers one issue.

If any item is still pending, `route_after_prepare` sends the graph to `human_review_interrupt`. That node calls LangGraph `interrupt()` with the pending review packages. The SQLite checkpoint stores the paused state. The run status becomes `AWAITING_HUMAN`. Execution stops until a person resumes the same analysis identifier.

The web workspace and the terminal both present the same three choices. The web form requires a decision for every pending item and a reviewer name before submit. Resume uses `resume_review` in `graph/execution.py`, which continues the checkpointed graph with `Command(resume=...)`.

## 5. What happens for each decision

### Accept a listed interpretation

Example: accept the 90-day notice period and explain that Section 9.2 controls.

1. `record_human_decisions` receives the resume payload.
2. `validate_human_decision` checks the review identifier, requires the selected text to be one of the listed alternatives, and requires a justification.
3. The `HumanDecision` is stored in `human_decisions`, keyed by `review_id`.
4. Each related finding is revised. `human_resolution` becomes `ACCEPTED` and `interpretation_status` becomes `RESOLVED`. Classification stays `AMBIGUOUS`. The previous finding is appended to revision history.
5. Because the decision type is `ACCEPT_INTERPRETATION`, the graph routes to `review_agent` for reassessment.

Python records the human judgment. It does not rewrite the original quotations or automatically change the finding's `AMBIGUOUS` status. `RESOLVED` means the interpretation was resolved for this review. It does not amend the contract. The later model turn can update the analytical findings after reading the decision. A closed acceptance does not open a second approval cycle.

### Provide an alternative interpretation

Example: the reviewer writes that the 90-day clause applies only after the first renewal, and explains that reading.

1. Validation requires a non-blank `selected_interpretation` and a justification. The text does not have to match a listed option.
2. The decision is stored the same way as an acceptance.
3. Related findings are revised with `human_resolution: PROVIDED` and `interpretation_status: RESOLVED`. Classification stays `AMBIGUOUS`.
4. The graph routes to `review_agent` for reassessment.

This is the path for a reading that is not among the options the review package listed.

### Leave unresolved

Example: the reviewer cannot determine which notice period governs and leaves the question open.

1. Validation clears `selected_interpretation`. A missing justification is filled with the default unresolved text.
2. The decision is stored.
3. Related findings are revised with `human_resolution: UNRESOLVED` and `interpretation_status: UNRESOLVED`. Classification stays `AMBIGUOUS`.
4. If this submission contains no acceptance and no provided interpretation, the model is not called for this decision alone.
5. If other questions are still unanswered, the graph returns to `prepare_human_review`. If every pending question is now decided, the graph goes to `generate_report`.

`LEAVE_UNRESOLVED` keeps the issue in the report. `reporting/status.py` sets `COMPLETE_WITH_UNRESOLVED_ISSUES` when any recorded decision is `LEAVE_UNRESOLVED`, or when a finding remains `AMBIGUOUS`, `UNVERIFIED`, `PENDING`, or `UNRESOLVED`.

### Invalid decision

If the payload is missing, names an unknown `review_id`, omits a required interpretation or justification, or tries to accept text that is not on the list, `record_human_decisions` sets `invalid_human_decision` and routes back to `human_review_interrupt`. The person is asked to submit a corrected decision. A review identifier that already has a decision is skipped rather than applied twice.

## 6. Complete decision routing

```mermaid
flowchart TD
  ambiguity[Material ambiguity] --> prepare[prepare_human_review]
  prepare --> interruptNode[LangGraph interrupt]
  interruptNode --> checkpoint[SQLite checkpoint]
  checkpoint --> submit[User submits decision]
  submit --> record[record_human_decisions]
  record --> valid{Valid decision?}
  valid -->|No| interruptNode
  valid -->|Yes| kind{Decision type}
  kind -->|Accept| accepted[Mark ACCEPTED]
  kind -->|Provide interpretation| provided[Mark PROVIDED]
  kind -->|Leave unresolved| unresolved[Mark UNRESOLVED]
  accepted --> reassess[review_agent reassessment]
  provided --> reassess
  reassess --> validate[validate_review]
  validate --> more{Further issues?}
  more -->|Yes| reviewLoop[Continue review or human review]
  more -->|No| report[generate_report]
  unresolved --> pending{Other questions pending?}
  pending -->|Yes| prepare
  pending -->|No| report
```

`record_human_decisions_node` sets `human_route` from the decisions applied in that resume:

| Decisions in this resume | Next action |
|--------------------------|-------------|
| Any `ACCEPT_INTERPRETATION` or `PROVIDE_INTERPRETATION` | Reinvoke `review_agent` |
| Only `LEAVE_UNRESOLVED`, and other questions remain | Return to `prepare_human_review` |
| Only `LEAVE_UNRESOLVED`, and no questions remain | `generate_report` |
| Invalid or missing decision | Return to `human_review_interrupt` |

An acceptance or a provided interpretation takes priority over remaining questions. The model reassesses first. After that reassessment and validation, any still-open questions can return to human review.

`route_after_human_decisions` in `graph/routing.py` follows the stored `human_route`. If that value is absent, it sends an invalid decision back to the interrupt, sends a reassessment case to `review_agent` when `human_requires_reassessment` is set, otherwise returns to prepare when items remain pending, and otherwise generates the report.

## 7. What exactly gets updated

Inside `human_review/decisions.py`, Python records the decision and changes the finding's `human_resolution` and `interpretation_status` fields. Classification and original evidence stay in place.

`_revise_finding` also appends the previous finding to `FindingRecord.history` and increments `current_revision`.

The original evidence, quotations, page numbers, and the finding's analytical status are left in place by this step. The human interpretation lives on the `HumanDecision` and on `human_resolution`.

After the model reassesses, `review_agent_node` calls `_preserve_human_resolution`. If the model returns `human_resolution: NOT_REQUIRED` for a finding that already has a recorded human resolution, the earlier human resolution is kept.

`core/reducers.py` merges `human_decisions` by `review_id` and merges findings by `finding_id`, so a repeated resume does not create a second decision for the same review item.

## 8. What is sent to the model after human intervention

When reassessment is required, `agents/review_context.py` appends a user message headed `PRIOR HUMAN DECISIONS`. The serialized decisions look like:

```json
{
  "review_001": {
    "review_id": "review_001",
    "decision_type": "ACCEPT_INTERPRETATION",
    "selected_interpretation": "90-day termination notice",
    "justification": "The parties confirmed that Section 9.2 controls.",
    "reviewer": "reviewer-1",
    "timestamp": "2026-12-20T21:48:00+00:00"
  }
}
```

The same message tells the model to distinguish the human-provided interpretation from original contractual evidence, and not to treat a human decision as an amendment to the contract. The analysis-context block repeats the same instruction.

The model then reassesses the affected findings and any dependent rules. `validate_review` checks the updated review. If the review is complete, the graph generates the report. If a material ambiguity remains, human review can open again for items that still need a decision.

## 9. What the report keeps

The deterministic report includes the recorded `human_decisions`. Resolved and unresolved ambiguities stay visible, including classification `AMBIGUOUS` together with verification `SUPPORTED` and interpretation `UNRESOLVED` or `RESOLVED`. A completed run that still has a `LEAVE_UNRESOLVED` decision, or a finding whose interpretation or human resolution is `UNRESOLVED`, is reported as `COMPLETE_WITH_UNRESOLVED_ISSUES`.

The executive summary may later be rewritten for readability. That presentation step does not change the recorded decisions or the findings.

## 10. Relevant files

| File | Responsibility |
|------|----------------|
| `agents/review_schemas.py` | Defines the structured-output flags and enums |
| `agents/reviewer.py` | Interprets model output and derives human-review requirements |
| `agents/review_parse.py` | Copies `human_review_question` onto the finding |
| `agents/review_context.py` | Adds human decisions to model context |
| `graph/nodes.py` | Prepares items, interrupts, and records human responses |
| `graph/routing.py` | Routes execution after validation and after decisions |
| `graph/execution.py` | Resumes the checkpointed graph |
| `human_review/prepare.py` | Constructs review items and pending-item lists |
| `human_review/package.py` | Structures evidence and interpretation options |
| `human_review/decisions.py` | Validates and records decisions |
| `human_review/serialize.py` | Builds the interrupt and API payloads |
| `core/models.py` | `HumanReviewItem`, `HumanDecision`, and resolution enums |
| `core/reducers.py` | Merges state updates by `review_id` and `finding_id` |
| `reporting/status.py` | Marks a finished review complete with unresolved issues |
| `web/src/HumanReview.tsx` | Collects the three decision types in the web workspace |

The important distinction is that a human interpretation is a recorded judgment about the contract. The original contractual evidence and the human judgment stay separate, so the report can show both the cited language and the decision that followed from it.
