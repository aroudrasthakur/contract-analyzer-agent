# Validation architecture

This document follows one reviewer response on `main` at `fbd886b`, from model generation through schema checks, business checks, evidence grounding, deterministic validation, and possible repair.

The review agent performs three separate kinds of validation:

1. **Structural validity** — the JSON matches `StructuredReview`.
2. **Application-level consistency** — the review obeys rulebook and finding rules.
3. **Evidence grounding** — quoted language exists on the cited original pages.

Passing all three improves reliability. It does not independently prove that the model's contractual interpretation is correct.

All paths below are relative to `contract_analysis/` unless noted.

## 1. Initial LLM response

Suppose the submitted contract contains:

- Page 1, Section 3.3: `Customer shall pay invoices within 30 calendar days of receipt.`
- Page 3, Section 9.1: `Customer shall pay invoices within 45 calendar days of receipt.`

The reviewer identifies conflicting payment deadlines.

Relevant files:

- `agents/reviewer.py`
- `agents/review_schemas.py`
- `agents/review_schema.py`
- `runtime/llm_gateway.py`

`review_agent_node` calls `ReviewAgent.invoke`, which performs one model interaction through `OpenAIReviewModel.complete`. That request uses a strict JSON Schema from `structured_review_json_schema()`. For `gpt-5*` models the request uses the Responses API via `openai_review_text_format()`; otherwise it uses Chat Completions via `openai_review_response_format()`.

The illustrative object below uses the actual schema field names. Other rule rows are omitted for readability. An actual initial response must include all 31 applicability rows and all 31 outcome rows.

```json
{
  "classification": {
    "primary_type": "SERVICE_AGREEMENT",
    "secondary_types": [],
    "confidence": "HIGH",
    "explanation": "The contract governs technology services.",
    "evidence": []
  },
  "rule_applicability": [
    {
      "rule_id": "FIN-02",
      "applicable": true,
      "applicability_reason": "The agreement establishes invoice payment deadlines.",
      "supporting_evidence": [
        {
          "page_number": 1,
          "section_id": "3.3",
          "exact_quote": "Customer shall pay invoices within 30 calendar days of receipt."
        }
      ]
    }
  ],
  "rule_outcomes": [
    {
      "rule_id": "FIN-02",
      "classification": "AMBIGUOUS",
      "finding_ids": ["payment_conflict"],
      "notes": "Two conflicting payment deadlines."
    }
  ],
  "findings": [
    {
      "finding_id": "payment_conflict",
      "issue_id": null,
      "rule_id": "FIN-02",
      "rule_ids": ["FIN-02", "CMP-02", "CMP-03"],
      "title": "Conflicting payment deadlines",
      "observation": "Sections 3.3 and 9.1 specify different deadlines.",
      "status": "AMBIGUOUS",
      "severity": "MEDIUM",
      "confidence": "HIGH",
      "reasoning": "Both provisions govern the same invoices without a precedence rule.",
      "evidence": [
        {
          "page_number": 1,
          "section_id": "3.3",
          "exact_quote": "Customer shall pay invoices within 30 calendar days of receipt."
        },
        {
          "page_number": 3,
          "section_id": "9.1",
          "exact_quote": "Customer shall pay invoices within 45 calendar days of receipt."
        }
      ],
      "related_evidence": [],
      "conflicting_evidence": [],
      "missing_information": [
        "Which payment deadline controls?"
      ],
      "alternative_interpretations": [
        "Payment is due within 30 days.",
        "Payment is due within 45 days."
      ],
      "recommended_action": "Clarify the controlling payment deadline.",
      "affected_parties": ["Customer", "Provider"],
      "company_policy_ids": [],
      "criterion_assessments": [],
      "calculation_records": [],
      "consequences": "Uncertainty regarding late payment obligations.",
      "verification_status": "AMBIGUOUS",
      "human_review_question": "Which payment deadline should govern?"
    }
  ],
  "verification_results": [
    {
      "finding_id": "payment_conflict",
      "verdict": "AMBIGUOUS",
      "explanation": "Both interpretations have contractual support.",
      "additional_evidence": []
    }
  ],
  "review_status": "needs_human",
  "needs_additional_investigation": false,
  "needs_human_judgment": true,
  "human_review_questions": [
    "Which payment deadline should govern?"
  ],
  "investigation_notes": "No controlling precedence provision identified."
}
```

If this object is complete, schema-valid, business-valid, and the quotations match the extracted pages, the run does not treat the conflict as a repair error. `AMBIGUOUS` is a valid analytical result. After `validate_review`, the graph routes to human review.

## 2. Validation pipeline

Inside `review_agent_node` → `ReviewAgent.invoke`, in order:

| Step | File | Function | What is checked |
|------|------|----------|-----------------|
| Provider transport | `runtime/llm_gateway.py` | `OpenAIReviewModel.complete` → `review_turn_from_provider` | Tool calls, refusal, truncation, empty content, JSON object presence |
| Transport handling | `agents/reviewer.py` | `ReviewAgent.invoke` | `refusal`, `incomplete`, and `empty` become `PARSE_ERROR` |
| Pydantic schema | `agents/review_parse.py`, `agents/review_schemas.py` | `parse_review_draft` → `StructuredReview.model_validate_json` | Required fields, types, enums, extra properties, field validators |
| Schema error text | `agents/review_parse.py` | `format_schema_errors` | Rewrites `ValidationError` into field-path messages |
| Business validation | `agents/review_business.py` | `validate_review_business` | Mandatory rules, coverage of the 31-rule book, finding consistency, references |
| Business error text | `agents/review_business.py` | `format_business_errors` | Joins business failures into one repair message |
| Materialization and grounding | `agents/review_parse.py` | `materialize_review` → `ground_quote` | Convert the draft into `Finding` and related objects; locate quotations on original pages |
| Parse or business repair | `agents/reviewer.py` | `_parse_error_result` | Builds `STRUCTURED OUTPUT PARSING FAILURE` or `STRUCTURED OUTPUT BUSINESS VALIDATION FAILURE` |

Inside `validate_review_node`:

| Step | File | Function | What is checked |
|------|------|----------|-----------------|
| Citations | `validation/citations.py` | `validate_review_citations` | Quotes, pages, offsets, unreadable source, absence claims |
| Coverage | `validation/coverage.py` | `validate_rule_coverage` | Accumulated applicability, outcomes, findings, extraction gaps, company policy |
| Rule identifiers | `graph/nodes.py` | `_rule_id_issues` | Unknown rule IDs and incomplete finding structure |
| Arithmetic | `graph/nodes.py`, `tools/calculator.py` | `_calculation_issues` → `Calculator.compute` | Recorded calculation results |
| Verification | `graph/nodes.py` | `_verification_issues` | Model verdicts and remaining unresolved interpretation |
| Consistency | `validation/consistency.py` | `validate_review_consistency` | Rule-finding alignment, ambiguity classification, human escalation, verification completeness, calculation association |
| Route | `graph/nodes.py` | `_choose_validate_route` | Correction, human review, or report |
| Downstream feedback | `agents/feedback.py` | `feedback_for_issues` | Builds `VALIDATION FEEDBACK` when the route is `review_agent` |

After those checks the graph can:

- return to `review_agent` for correction or investigation
- pause for human review
- generate the report

Schema and business failures never reach `validate_review`. Citation, coverage, arithmetic, and verification checks run only after a review draft has been materialized into graph state.

## 3. Error type A: Provider and transport errors

File: `runtime/llm_gateway.py`

`OpenAIReviewModel.complete` calls `review_turn_from_provider`, which dispatches to `review_turn_from_response` or `review_turn_from_completion`. Those functions map one provider result onto a transport outcome. Tool calls take priority. Review JSON is left unparsed at this stage.

| Outcome | How it is detected | Behavior |
|---------|--------------------|----------|
| Model refusal | Chat `message.refusal`, or Responses content part `refusal` | Structured-output failure; repair loop |
| Truncated response | Chat `finish_reason` of `length` or `content_filter`; Responses `status=incomplete` or reason `max_output_tokens` / `content_filter` | Structured-output failure; repair loop |
| Empty response | No tool calls and blank content | Structured-output failure; repair loop |
| Invalid JSON or non-object JSON | Content is present but not a JSON object | Gateway marks `unstructured`; `parse_review_draft` then reports a parsing failure; repair loop |
| API timeout | Provider request exceeds `CONTRACT_ANALYSIS_LLM_REQUEST_TIMEOUT_SECONDS` | Provider exception; run fails |
| Authentication failure | OpenAI `AuthenticationError` | Provider exception; run fails |

`ReviewAgent.invoke` treats `refusal`, `incomplete`, and `empty` as transport failures and converts them through `_parse_error_result` into `PARSE_ERROR` with messages such as:

```text
provider refused to produce a structured review
provider truncated the structured review or stopped for content filtering
provider returned empty content without tool calls
```

Those failures enter the same repair path as schema errors. The graph returns to `review_agent` unless the same-error retry cap is exhausted.

Any exception raised by the model call is caught in `ReviewAgent.invoke` and returned as `MODEL_ERROR`. `review_agent_node` then sets `run_status` to `FAILED` with `unrecoverable provider failure: ...`. `route_after_review_agent` sends that run to `generate_report`. Timeouts and authentication failures follow this path. They do not enter the repair loop.

## 4. Error type B: Pydantic schema errors

Files:

- `agents/review_schemas.py`
- `agents/review_parse.py`
- `agents/review_schema.py`

These checks concern the structure of the response. They do not decide whether the contractual interpretation is correct.

`ReviewAgent.invoke` calls `parse_review_draft`. That function first rejects empty content, invalid JSON, and JSON that is not an object. Those messages are application-written. Pydantic then raises at:

```python
StructuredReview.model_validate_json(text)
```

`StructuredReview` and its nested review models use `extra="forbid"` and `strict=True`. Field validators also reject unknown rule identifiers, blank quotations, and unregistered calculator operations. `format_schema_errors` rewrites the `ValidationError` into field-path messages.

| Incorrect output | Reason rejected |
|------------------|-----------------|
| `"classification": "SERVICE_AGREEMENT"` | Expected an object |
| `"applicable": "true"` | Expected a boolean |
| `"severity": "EXTREME"` | Invalid enum |
| `"page_number": 0` | Page numbering must start at 1 |
| `"exact_quote": "   "` | Quote cannot be blank |
| `"rule_id": "FIN-99"` | Unknown rule |
| Missing `title` | Required field |
| Unexpected property | Extra fields forbidden |

Example repair feedback:

```text
STRUCTURED OUTPUT PARSING FAILURE
structured review output failed schema validation:
classification: Expected object, received string.
Return a StructuredReview object that satisfies the required schema, or tool calls.
```

The provider is asked for strict structured output, which should prevent most of these errors. Local Pydantic validation still runs on every non-tool response.

## 5. Error type C: Business validation errors

File: `agents/review_business.py`

`ReviewAgent.invoke` calls `validate_review_business` after a schema-valid draft is parsed. The response is structurally valid and still violates application requirements. Pydantic accepts the object. Business validation rejects it.

Example:

```json
{
  "rule_id": "GEN-01",
  "applicable": false,
  "applicability_reason": "Not applicable",
  "supporting_evidence": []
}
```

`GEN-01` is mandatory (`GEN-01` through `GEN-03` and `CMP-01` through `CMP-05`). Mandatory rules cannot be marked not applicable.

| Error | Validation requirement |
|-------|------------------------|
| Duplicate rule ID | Every applicability or outcome `rule_id` must be unique |
| Missing initial rule row | On the first review, all 31 rules must appear exactly once in applicability and outcomes |
| Generic exclusion reason | Exclusions cannot use `N/A` or `not applicable` |
| Missing-language exclusion | Missing language alone is not sufficient justification for exclusion |
| Applicable rule marked `NOT_APPLICABLE` | Applicable rules cannot have that outcome |
| Excluded rule not marked `NOT_APPLICABLE` | Excluded rules must have that outcome |
| `CLEAR` finding with non-`NONE` severity | Clear findings must use severity `NONE` |
| `RISK_IDENTIFIED` without evidence | Requires at least one quotation |
| `RISK_IDENTIFIED` with severity `NONE` | Requires severity above `NONE` |
| `MISSING` with `HIGH` severity | `MISSING` allows `NONE` or `LOW` only |
| Unknown finding reference | Outcome or verification `finding_id` must exist in the draft or current state |
| Unknown company policy ID | Policy must actually be loaded |
| Duplicate finding ID | Finding identifiers in one response must be unique |
| Finding status `NOT_APPLICABLE` | Rule exclusion must not create a substantive finding |

Correction turns skip the initial 31-row coverage check. Later completeness is enforced by `validate_review`.

Example repair feedback:

```text
STRUCTURED OUTPUT BUSINESS VALIDATION FAILURE
structured review output failed business validation:
rule_applicability[0].applicable: mandatory rule GEN-01 cannot be not applicable.
Repair each named field. For an excluded rule, give a positive scope reason or mark the rule applicable and review it.
```

Schema and business failures share `PARSE_ERROR` routing. The feedback header is what distinguishes them.

## 6. Error type D: Evidence validation errors

Files:

- `agents/review_parse.py` (`ground_quote`)
- `validation/citations.py`

Suppose the model claims:

```json
{
  "page_number": 1,
  "section_id": "3.3",
  "exact_quote": "Customer shall pay invoices within 60 calendar days."
}
```

The original contract says 30 days. The response can pass schema and business validation and still fail evidence validation.

`materialize_review` calls `ground_quote` to locate each quotation on the original pages. A unique match receives original offsets and `citation_match=EXACT`. An unlocated quotation is kept with `UNCHECKED` status so citation validation can report it.

`validate_review_node` then calls `validate_review_citations`, which checks live `Document` pages. It does not decide whether the quoted text supports the conclusion.

| Error | Issue type |
|-------|------------|
| Nonexistent page | `INVALID_CITATION` |
| Fabricated or paraphrased quotation | `INVALID_CITATION` |
| Quote found on a different page | `INVALID_CITATION` |
| Offsets that do not match the unique source location | `INVALID_CITATION` |
| Section identifier inconsistent with nearby source text | `INVALID_CITATION` |
| Multiple indistinguishable matches on the cited page | `INVALID_CITATION` (`requires_human_review=true`) |
| Evidence from an unreadable page | `EXTRACTION_FAILURE` |
| `MISSING` finding with incomplete extraction | `EXTRACTION_FAILURE` |
| `MISSING` finding with no evidence and no absence scope | `INCOMPLETE_ANALYSIS` |

Python checks whether the quoted language exists in the source document. A fabricated 60-day quotation becomes `INVALID_CITATION` and is correctable, so the graph returns to `review_agent` with validation feedback.

## 7. Error type E: Rule coverage errors

File: `validation/coverage.py`

`validate_review_node` calls `validate_rule_coverage`. These checks examine accumulated analysis state, not only the latest response. After a correction, combined state might still lack an evaluation for `CMP-05`.

Typical messages:

```text
Rule CMP-05 has no applicability decision.
Rule CMP-05 requires a finding or rule outcome but none was recorded.
```

`feedback_for_issues` then wraps open issues as:

```text
VALIDATION FEEDBACK
Correct only the affected findings or retrieve the necessary source text.
Do not alter unaffected findings unnecessarily.
Do not treat this feedback as contractual language.

- issue_id=... type=MISSING_RULE_EVALUATION rule_id=CMP-05 Rule CMP-05 requires a finding or rule outcome but none was recorded. suggested_followup=Complete review of rule CMP-05.
```

Possible issue types include:

- `MISSING_RULE_EVALUATION`
- `INVALID_APPLICABILITY`
- `INCOMPLETE_ANALYSIS`
- `EXTRACTION_FAILURE` for partial or unreadable pages

Coverage also requires a company-policy evaluation when a policy file was loaded.

## 8. Error type F: Arithmetic errors

Files:

- `graph/nodes.py` → `_calculation_issues`
- `tools/calculator.py` → `Calculator.compute`

`validate_review_node` calls `_calculation_issues`, which recalculates each recorded operation with `Calculator.compute`.

Example:

| Calculation | Value |
|-------------|--------|
| Monthly fee | `$8,500` |
| Duration | `24` months |
| Model's recorded result | `$216,000` |
| Python `Decimal` calculator result | `$204,000` |
| Difference | `$12,000` |

Python independently recalculates the recorded operation with the deterministic calculator. A mismatch, or a calculation that cannot be reproduced, raises `UNSUPPORTED_CONCLUSION` and requests correction.

This validates calculations the model recorded. It does not guarantee that the model discovered every necessary calculation.

## 9. Error type G: Semantic verification issues

Files:

- `agents/reviewer.py` → `_investigation_ids`, `_human_ids`
- `graph/nodes.py` → `_verification_issues`

`ReviewAgent.invoke` uses `_investigation_ids` and `_human_ids` after materialization. `validate_review_node` then calls `_verification_issues`.

The model may return one of these verification verdicts:

| Verdict | Meaning |
|---------|---------|
| `SUPPORTED` | Evidence supports the conclusion |
| `PARTIALLY_SUPPORTED` | Evidence supports only part of the conclusion |
| `UNSUPPORTED` | Evidence does not justify the conclusion |
| `AMBIGUOUS` | Multiple interpretations remain supported |

`Verdict` does not include `NOT_APPLICABLE`. That value is a finding or rule-outcome classification.

Python interprets these verdicts and routes the workflow:

| Condition | Handling |
|-----------|----------|
| Unresolved interpretation on a material `AMBIGUOUS` finding | `AMBIGUITY` issue, `requires_human_review=true`; human review if no correctable issues remain |
| `UNSUPPORTED` or `PARTIALLY_SUPPORTED` when interpretation is not awaiting a human decision | `UNSUPPORTED_CONCLUSION`; return to `review_agent` for investigation |
| `UNVERIFIED` finding that is not awaiting human interpretation | Investigation identifiers; return to `review_agent` |
| Verification references an unknown finding | `INCOMPLETE_ANALYSIS` |
| Adverse finding has no current verification result, or the finding verdict disagrees | `INCOMPLETE_ANALYSIS` |

An ambiguous finding is a valid analytical result. In the payment-deadline example, both quotations can match the source, coverage can be complete, verification can be `SUPPORTED`, and the remaining unresolved interpretation still goes to human review. After a human accepts or provides a reading, classification stays `AMBIGUOUS` and `interpretation_status` becomes `RESOLVED`. That closed decision does not reopen approval.

Citation matching, semantic verification, interpretation status, and human-review status are independent. `Evidence.citation_match` records whether the quote matches original page text. After a successful match, `validate_review` persists `citation_match=EXACT`. `Finding.verification_status` and `VerificationResult.verdict` record whether the quoted language supports the conclusion. `Finding.interpretation_status` records whether competing readings still need a review decision. The same review agent performs any further semantic investigation. There is no separate verification agent.

## 9a. Error type H: Consistency errors

File: `validation/consistency.py` → `validate_review_consistency`

These checks run in `validate_review_node` after the review has been merged into state.

| Condition | Handling |
|-----------|----------|
| `CLEAR` rule outcome linked to a `RISK_IDENTIFIED`, `MISSING`, or `AMBIGUOUS` finding | `INCONSISTENT_RULE_OUTCOME`; correction required. Free-text notes do not excuse the mismatch. |
| Two or more competing interpretations remain unresolved while classification is not `AMBIGUOUS` | `INCONSISTENT_FINDING_CLASSIFICATION`; request reclassification |
| Material unresolved ambiguity missing competing interpretations or a clarification question | `INCOMPLETE_ANALYSIS`; correction required |
| Material unresolved ambiguity with those details present | `AMBIGUITY`; route to human review |
| Calculation record missing operation, operands, or result; result disagrees with replay or a recorded calculator tool execution; financial discrepancy without a calculation | `UNSUPPORTED_CONCLUSION` |

Python names the inconsistency. The reviewer decides the contractual correction.

## 10. How errors are handled

```mermaid
flowchart TD
  llm[LLM response] --> transport{Transport valid?}
  transport -->|Provider exception| failed[Failed report]
  transport -->|Recoverable output failure| repair[Generate repair feedback]
  transport -->|Yes| schema{Schema valid?}
  schema -->|No| repair
  schema -->|Yes| business{Business valid?}
  business -->|No| repair
  business -->|Yes| materialize[Materialize findings]
  materialize --> validate[Deterministic validation]
  validate -->|Correctable issues| repair
  validate -->|Material ambiguity| human[Human review]
  validate -->|Complete| report[Generate report]
  repair --> cap{Same error retry limit reached?}
  cap -->|No| append[Append feedback to conversation]
  append --> llm
  cap -->|Yes| incomplete[Incomplete report]
  human -->|Reassessment| llm
  human -->|No further review| report
```

Routing details:

- `route_after_review_agent` sends `parse_error` back to `review_agent` unless `run_status` is `INCOMPLETE`.
- `route_after_review_agent` sends `model_error` to `generate_report` with `FAILED`.
- `_choose_validate_route` and `route_after_validate` return correctable validation issues (`INVALID_CITATION`, `MISSING_RULE_EVALUATION`, `INVALID_APPLICABILITY`, `INCOMPLETE_ANALYSIS`, `UNSUPPORTED_CONCLUSION`, and related types) to `review_agent` when they do not require human review.
- Human issue types are `AMBIGUITY`, `UNSUPPORTED_INPUT`, and `EXTRACTION_FAILURE`.
- `register_repair_attempt` fingerprints the error kind plus normalized error text through `fingerprint_repair`. The same error may be repaired twice. A third identical failure sets `run_status` to `INCOMPLETE` with `Review repair stopped after 2 retries of the same error.` A different error starts a new count. Alternating errors therefore do not exhaust the same-error cap; the LangGraph recursion limit remains the bound that stops an endless loop.
- `GraphRecursionError` is also treated as incomplete execution, never as a completed review.

`prepare_review_messages` calls `append_pending_context` to append repair feedback. If the latest user message is not already the exact current feedback, a new `VALIDATION FEEDBACK` message is added. The original contract text stays in the conversation prefix and is not repeated.

## Files controlling the recovery loop

| File | Function | Responsibility |
|------|----------|----------------|
| `agents/reviewer.py` | `_parse_error_result` | Builds schema and business failure feedback |
| `agents/reviewer.py` | `_investigation_ids`, `_human_ids` | Classifies investigation vs human review |
| `agents/feedback.py` | `feedback_for_issues` | Builds downstream validation feedback |
| `agents/review_context.py` | `append_pending_context` | Appends feedback to conversation history |
| `graph/repair.py` | `register_repair_attempt` | Fingerprints errors and enforces the retry limit |
| `graph/nodes.py` | `review_agent_node`, `validate_review_node` | Updates state and determines validation outcomes |
| `graph/routing.py` | `route_after_review_agent`, `route_after_validate` | Selects the next node |

## Related run failures outside the reviewer response

These stop the graph before or beside the review loop:

- PDF parse failure routes to `generate_report` with `FAILED`.
- A contract that does not fit the configured model context is unsupported input and does not start review.
- User cancellation marks the run `INCOMPLETE`.
