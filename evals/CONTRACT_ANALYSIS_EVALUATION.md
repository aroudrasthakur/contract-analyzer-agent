# Contract Analysis Agent: Evaluation Report

**Evaluation date:** December 21, 2026  
**Scope:** 12 synthetic contracts, 33 pages, 31 general review rules, one completed run per document.  
**Artifact:** Repository-ready evaluation of the single-reviewer LangGraph architecture.  
**Evidence:** Original golden set and key, 12 final finding reports (Equipment Monitoring supplied as two finding descriptions rather than the full report), and 12 rule-level reasoning exports. The exact deployed commit, provider settings, intermediate model payloads and run-specific traces were not supplied for this evaluation. The architecture below reflects the documented current design, not a fresh audit of the active Git branch.

## 1. Executive verdict

**The simplified architecture is a viable prototype, but the current reviewer is not sufficiently reliable for unattended contract review.**

The system performs meaningful full-document reasoning: it detects financial discrepancies, recognizes legitimate exceptions, applies explicit contractual precedence, cites source passages, and can pause for human review. The lightweight single-reviewer design is therefore worth retaining as the baseline.

However, it misses material conflicts, inconsistently classifies recognized ambiguity, and treats identical risk provisions differently across documents. The validation and reporting layers also permit apparently contradictory outcomes. A strict schema can guarantee output shape; neither schema validity nor self-verification establishes substantive completeness.

| Measurement | Result | Interpretation |
|---|---:|---|
| Original targeted findings detected | 14 / 16 (87.5%) | Finding detection only |
| Original explicit ambiguities detected | 7 / 9 (77.8%) | Five detected conflicts were labeled as risks in final reports |
| Original target classification, exact final label | 9 / 16 (56.3%) | Missing findings count as incorrect; human decisions complicate comparison |
| Rule rows returned | 372 / 372 | All 31 rules had a row in each reasoning export; not proof of accuracy |
| Additional reported findings | 10 | Seven provisionally supported; two rejected as actionable findings; one indeterminate |
| Shared-template liability carve-out detection | 4 / 8 (50.0%) | Same clause, different outcomes |
| Shared-template notice concern detection | 3 / 9 (33.3%) | Uses a combined notice-mechanics issue definition |
| Correctly handled explicit amendment / scoped payment exception | 2 / 2 | Positive controls |
| Provider/model failures reported | 0 in 11 complete reports | No reliability guarantee from this small sample |

**Recommendation:** Keep the single logical reviewer, full-document context for short inputs, deterministic tools, strict transport schema, Python validation, LangGraph checkpoints and human review. Improve the semantic decision process, consistency validation, state integrity and evaluation harness before introducing specialists, retrieval or wholesale orchestration changes.

## 2. Evaluation methodology and scope

- The original answers were authored before the runs. They deliberately cover synthetic conflicts, omissions, arithmetic defects, clean controls and commercial risks.
- Match findings one-to-one by the underlying issue and supporting contract language. A finding linked to multiple rules counts once. Finding titles and IDs are not grading keys.
- Use the final reported classifications for the raw classification matrix. A human-selected operational interpretation can resolve a review question without changing the original contractual conflict; this is evaluated separately.
- A result is not marked incorrect solely for being absent from the original targeted golden key. Additional findings were adjudicated against the source PDFs and rule-level reasoning.
- To avoid adding only issues that the model happened to find, the supplemental scoring policy is applied to every matching document in the designated template family, including misses.
- A `CLEAR` rule outcome means the reviewer found no actionable issue under that rule, not that the entire contract is safe. `NOT_APPLICABLE` must have a positive scope rationale.
- The dataset contains related synthetic templates, not a representative sample of production contracts. One run per document measures cross-document consistency but **cannot establish same-input repeatability**.
- The reported metrics are engineering judgments under the stated policy, not attorney-adjudicated ground truth or a measure of legal enforceability. Do not deploy on the basis of these numbers alone.

### Original benchmark inventory

| Document | Pages | Original targeted issues | Reported findings | Matched original | Main result |
|---|---:|---:|---:|---:|---|
| Ambiguous Technology Services | 3 | 6 | 6 | 6 | All issues found; ambiguity labels and human-review references inconsistent |
| Clean Master Services | 7 | 0 | 0 | 0 | Correct clean outcome; party names missing in report |
| Data Operations Services | 5 | 3 | 2 | 2 | Missed ownership transfer contradiction |
| Equipment Monitoring | 2 | 0 | 2 | 0 | Valid added liability and notice concerns |
| Field Support | 2 | 0 | 4 | 0 | Correct scoped payment exception; over-sensitive additional risk claims |
| Asset Tracking | 2 | 1 | 1 | 1 | Correct arithmetic; identical shared risks absent |
| Workflow Maintenance | 2 | 1 | 2 | 1 | Missing schedule detected; unnecessary signature-authenticity finding |
| Records Conversion | 2 | 0 | 1 | 0 | Express amendment correctly applied; valid added liability concern |
| Catalog Management | 2 | 1 | 2 | 1 | Renewal ambiguity correctly escalated; valid added notice concern |
| Platform Assistance | 2 | 1 | 1 | 0 | Missed explicit incident clock ambiguity; valid added liability concern |
| Inventory Processing | 2 | 2 | 2 | 2 | Both asymmetric commercial risks correct |
| Customer Analytics | 2 | 1 | 1 | 1 | Data-disclosure ambiguity correctly identified and left unresolved |
| **Total** | **33** | **16** | **24** | **14** | **Two original targets missed** |

## 3. Confusion matrices

### 3.1 Original gold: finding-level classification

Rows = expected issue classification; columns = actual final reported classification. `Not detected` means no matching finding. The additional row is deliberately **not labeled false positive**, because the original key is non-exhaustive.

| Expected / actual | RISK_IDENTIFIED | AMBIGUOUS | MISSING | UNVERIFIED | Not detected | Total |
|---|---:|---:|---:|---:|---:|---:|
| RISK_IDENTIFIED | 4 | 0 | 0 | 0 | 0 | 4 |
| AMBIGUOUS | 5 | 2 | 0 | 0 | 2 | 9 |
| MISSING | 0 | 0 | 3 | 0 | 0 | 3 |
| Additional, absent from original key | 7 | 0 | 2 | 1 | N/A | 10 |
| **Total** | **16** | **2** | **5** | **1** | **2** | **26** |

The four expected risk findings are two arithmetic discrepancies and two asymmetric commercial risks. The three expected missing findings are Exhibit C, blank execution fields, and Schedule A. The two correctly labeled ambiguities are Catalog Management renewal and Customer Analytics disclosure. The two missed ambiguities are Data Operations ownership and Platform Assistance receipt. The remaining five matched ambiguities were labeled risks in the final reports.

- **Target detection recall:** 14 / 16 = 87.5%.
- **Exact classification recall:** 9 / 16 = 56.25%.
- **Exact classification among matched original findings:** 9 / 14 = 64.29%.
- **Ambiguity label recall:** 2 / 9 = 22.22% on the final output. Two of the five risk-labeled ambiguity findings have a matching recorded human interpretation (Technology payment, Data termination); do not treat those as equivalent to an unexplained misclassification. The other three have no recorded matching interpretation (Technology termination, Technology ownership, Data payment).
- **Arithmetic/risk and missing label recall:** 4 / 4 and 3 / 3 respectively on the original targets. This does not establish broad financial or completeness accuracy.

The original key has no enumerated true-negative issue universe. An ordinary binary finding-level confusion matrix with invented TN counts would be invalid. A naive original-key precision of 14 / 24 = 58.3% would incorrectly penalize supported additional findings and should not be presented as substantive precision.

### 3.2 Document-level binary alert matrix (original gold only)

A positive document has at least one finding. This is a coarse alerting metric, not issue detection.

| Expected / predicted | Any finding | No finding |
|---|---:|---:|
| At least one original targeted finding | 8 | 0 |
| No original targeted findings | 3 | 1 |

Raw original-key alert accuracy = 9 / 12, precision = 8 / 11, recall = 8 / 8. Three alerts on original negative controls include supported additional concerns. Platform Assistance is counted positive even though the *intended* ambiguity was missed. This matrix is therefore not evidence of perfect recall.

### 3.3 Supplemental policy: conservative, systematically adjusted issue scores

For this internal evaluation only, adopt two explicit extra review requirements:

1. Identify confidentiality exposure beyond the general liability cap in the eight new templates that contain the shared carve-out and in Technology Services §8.2 (nine opportunities). Treat as an exposure disclosure, not an assertion that the carve-out is inherently unacceptable. Inventory Processing has a different liability design and is scored on its original targets.
2. Identify acknowledgment-dependent notice mechanics and/or missing delivery/contact details as **one combined notice-administration issue** in each of the nine new templates. This avoids double-counting related deficiencies. The three previously supplied contracts are not added to this narrow notice-policy test.

These choices are deliberately conservative in scope, but prescriptive about the two included risks. They must be frozen before future runs, reviewed with a domain expert and not retroactively treated as the original benchmark. Other reasonable risks may still be omitted.

| Document | Original gold | Supplemental liability | Supplemental notice | Revised expected | Matched revised | Other reported |
|---|---:|---|---|---:|---:|---:|
| Technology | 6 | Miss | Outside scope | 7 | 6 | 0 |
| Clean | 0 | Outside scope | Outside scope | 0 | 0 | 0 |
| Data | 3 | Outside scope | Outside scope | 3 | 2 | 0 |
| Equipment | 0 | Hit | Hit | 2 | 2 | 0 |
| Field | 0 | Hit | Hit | 2 | 2 | 2 |
| Asset | 1 | Miss | Miss | 3 | 1 | 0 |
| Workflow | 1 | Miss | Miss | 3 | 1 | 1 |
| Records | 0 | Hit | Miss | 2 | 1 | 0 |
| Catalog | 1 | Miss | Hit | 3 | 2 | 0 |
| Platform | 1 | Hit | Miss | 3 | 1 | 0 |
| Inventory | 2 | Not same clause | Miss | 3 | 2 | 0 |
| Customer | 1 | Miss | Miss | 3 | 1 | 0 |
| **Total** | **16** | **4 hits / 9** | **3 hits / 9** | **34** | **21** | **3** |

Equipment and Field notices are grouped under one canonical issue; notice risk versus missing details is not scored as a classification error in this supplemental issue-detection calculation. The liability policy adds four detections and five misses, including Technology. The notice policy adds three detections and six misses.

Of the three other reported findings:
- **Field RSK-05:** reject, because an exclusive venue interpretation was not supported by the permissive wording and no specific disadvantage was demonstrated.
- **Workflow GEN-03:** reject as an actionable finding; signature authentication is a general extraction limitation absent specific contrary evidence.
- **Field RSK-02:** indeterminate. Limited indemnity is accurately observed, but the report does not establish why other claim types require protection for this transaction.

| Expected / predicted | Finding detected | Finding not detected |
|---|---:|---:|
| Expected under scoped revised policy | 21 | 13 |
| No supported expected issue | 2 rejected + 1 indeterminate | TN not defined |

| Metric | Strict policy (indeterminate counted non-match) | Excluding indeterminate prediction |
|---|---:|---:|
| Precision | 21 / 24 = 87.50% | 21 / 23 = 91.30% |
| Recall | 21 / 34 = 61.76% | 21 / 34 = 61.76% |
| F1 | 72.41% | 73.68% |

If the indeterminate indemnity is later accepted as a separate target, there would be 22 TP, 13 FN and 2 FP; precision 91.67%, recall 62.86%, F1 74.58%. These scores are conditional, not a statistically validated estimate of real-world accuracy. Keep the original 87.5% targeted recall and this expanded-policy result labeled separately.

## 4. Which rules fail most?

### Prioritized failure patterns

| Rule / group | Observed evidence | Severity of engineering gap |
|---|---|---|
| CMP-03: ambiguity | Nine original ambiguity opportunities; seven detected, only two final labels AMBIGUOUS. Two explicitly missed. | Critical |
| CMP-02: contradiction | Technology identifies three conflicts; Data identifies two of three. Some final outcomes say CLEAR despite linked financial or missing findings in other runs. | Critical |
| RSK-03: IP ownership | Technology finds delivery/payment conflict; Data misses a structurally equivalent conflict and returns CLEAR. | High |
| CMP-05 / OBL-02: definitions and performance | Platform §§1 and 4 explicitly give two receipt triggers. Both rules return CLEAR. | High |
| FIN-02 / LIF-03: deadlines | Both payment conflicts and both convenience termination conflicts are detected but labeled as risks; two have a recorded interpretation. | High |
| RSK-01: liability | Shared carve-out flagged in 4 of 8 new contracts containing it, 4 of 9 including Technology. Severity varies MEDIUM versus HIGH. | High |
| OBL-05 / CMP-01: notices and completeness | Notice issue detected in 3 of 9 new templates. Catalog CMP-01 says CLEAR despite linked missing notice; Asset CMP-02 says CLEAR despite linked discrepancy. | High |
| RSK-02 / RSK-05: materiality | Field flags conventional limited indemnity and venue, while equivalent provisions elsewhere are CLEAR. | Medium |
| GEN-01: named parties | Rule notes understand names, final reports sometimes show only role labels or no parties. | High (data integrity) |
| GEN-03: execution | Workflow flags inability to authenticate typed signatures as document-specific issue; equivalent signatures elsewhere are CLEAR. Blank Technology signature blocks correctly detected. | Medium |
| RSK-09 / RSK-10: applicability | Four contracts each marked NOT_APPLICABLE, sometimes using only missing clause as justification. Requires positive scope basis. | Medium |

### Complete observed rule outcome distribution (12 reasoning exports)

These are **observed labels**, not a count of rule failures. Multiple rule rows can relate to the same issue. A frequent CLEAR label is not by itself evidence of failure. N/A stands for NOT_APPLICABLE.

| Rule | CLEAR | RISK_IDENTIFIED | AMBIGUOUS | MISSING | UNVERIFIED | N/A |
|---|---:|---:|---:|---:|---:|---:|
| CMP-01 | 9 | 0 | 0 | 3 | 0 | 0 |
| CMP-02 | 8 | 2 | 2 | 0 | 0 | 0 |
| CMP-03 | 7 | 2 | 2 | 1 | 0 | 0 |
| CMP-04 | 10 | 0 | 0 | 2 | 0 | 0 |
| CMP-05 | 11 | 1 | 0 | 0 | 0 | 0 |
| FIN-01 | 12 | 0 | 0 | 0 | 0 | 0 |
| FIN-02 | 10 | 2 | 0 | 0 | 0 | 0 |
| FIN-03 | 12 | 0 | 0 | 0 | 0 | 0 |
| FIN-04 | 10 | 2 | 0 | 0 | 0 | 0 |
| GEN-01 | 12 | 0 | 0 | 0 | 0 | 0 |
| GEN-02 | 11 | 0 | 0 | 1 | 0 | 0 |
| GEN-03 | 10 | 0 | 0 | 1 | 1 | 0 |
| LIF-01 | 12 | 0 | 0 | 0 | 0 | 0 |
| LIF-02 | 11 | 0 | 1 | 0 | 0 | 0 |
| LIF-03 | 10 | 2 | 0 | 0 | 0 | 0 |
| LIF-04 | 12 | 0 | 0 | 0 | 0 | 0 |
| OBL-01 | 12 | 0 | 0 | 0 | 0 | 0 |
| OBL-02 | 11 | 0 | 0 | 1 | 0 | 0 |
| OBL-03 | 12 | 0 | 0 | 0 | 0 | 0 |
| OBL-04 | 12 | 0 | 0 | 0 | 0 | 0 |
| OBL-05 | 8 | 2 | 0 | 2 | 0 | 0 |
| RSK-01 | 7 | 5 | 0 | 0 | 0 | 0 |
| RSK-02 | 10 | 2 | 0 | 0 | 0 | 0 |
| RSK-03 | 11 | 1 | 0 | 0 | 0 | 0 |
| RSK-04 | 11 | 0 | 1 | 0 | 0 | 0 |
| RSK-05 | 11 | 1 | 0 | 0 | 0 | 0 |
| RSK-06 | 12 | 0 | 0 | 0 | 0 | 0 |
| RSK-07 | 10 | 0 | 1 | 1 | 0 | 0 |
| RSK-08 | 12 | 0 | 0 | 0 | 0 | 0 |
| RSK-09 | 8 | 0 | 0 | 0 | 0 | 4 |
| RSK-10 | 8 | 0 | 0 | 0 | 0 | 4 |
| **Total** | 322 | 22 | 7 | 12 | 1 | 8 |

## 5. Architecture and failure localization

### Current documented architecture

```mermaid
flowchart TD
  S([START]) --> P[parse_document]
  P --> I[initialize_review]
  P -->|Extraction fails| R[generate_report]
  I -->|Context fits| A[review_agent]
  I -->|Context unsupported| R
  subgraph Loop[Single reviewer loop]
    A -->|Tool call| T[execute_tools]
    T --> A
    A -->|Schema or business rejection| A
    A -->|Structured review| V[validate_review]
    V -->|Correction required| A
  end
  V -->|Material uncertainty| H[prepare_human_review]
  subgraph Human[Human decision and checkpoint]
    H -->|Pending questions| X[human_review_interrupt]
    X --> D[record_human_decisions]
    D -->|Invalid decision| X
    D -->|Remaining questions| H
  end
  D -->|Reassessment| A
  D -->|No further review| R
  H -->|No pending questions| R
  V -->|Complete or incomplete| R
  A -->|Unrecoverable or bounded exit| R
  R --> E([END])
```

One model interaction per reviewer visit; Python handles the decision routing. The model reads a complete page-marked contract and rulebook, returns structured findings and applicability/outcome rows, or requests a deterministic tool. LangGraph retains state and supports tool returns, repair and human resumption. The reported default model was GPT-5.4-mini with low reasoning effort in the preceding architectural description; the exact configuration for these benchmark runs is not independently confirmed.

### Node-by-node failure assessment

| Node or component | Observed outcome | Diagnosis and action |
|---|---|---|
| parse_document | All reported pages marked COMPLETE; quotations trace to source. | No extraction failure evidenced. The two missed conflicts appear in readable text. Do not add OCR/chunking solely to address these failures. |
| initialize_review | All 372 rule rows returned. | No rule loading or context-fit failure evidenced. Full context does not guarantee attention to all relevant clauses. |
| review_agent | Correct arithmetic and precedence decisions; misses explicit receipt ambiguity and ownership conflict; labels competing readings as risks. | **Confirmed output-quality problem.** Tighten decision criteria and evaluate clause pairs/definitions explicitly. Intermediate drafts needed to determine if a finding was initially absent or lost. |
| Strict provider schema / Pydantic / business validation | Valid final structured reports exist, yet ambiguous findings and conflicting rule labels persist. | Shape correctness is not semantic correctness. Add cross-field invariants and targeted regression tests. Cannot infer provider schema error counts from final summaries. |
| execute_tools | Both deliberate financial discrepancies confirmed with calculator; Data calculation attached to invoice deadline conflict. | Arithmetic succeeds; investigate tool-result-to-finding association and calculation applicability. |
| validate_review | All runs supplied rule rows; 100% verification in some runs with missed findings. | Coverage measures evaluated rows, not issue recall. Exact quote matching proves provenance, not interpretation. Same-reviewer verification cannot independently discover omissions. |
| prepare_human_review | Catalog and Customer correctly escalated; Platform did not; Data payment conflict unaddressed. | Semantic miss or state/routing issue; cannot establish exact node at fault without prior structured outputs. |
| human_review_interrupt / record_human_decisions | Accept and leave-unresolved decisions recorded. Technology review ID associated with fee decision but reported as ownership issue. | Strong evidence of a review association defect in final output; inspect identity generation, checkpoint, merge and rendering before attributing root cause. |
| State / reducers / merge | GEN-01 reasoning knows party names while reports show placeholders or none; field-path results can disagree with finding links. | Potential classification serialization, merge or reporting defect. Compare the state at each transition. Do not assume the reducer is responsible without evidence. |
| generate_report / risk aggregation | Reports sometimes COMPLETE with unresolved entries; risk NONE with HIGH unresolved ambiguity; duplicate verification rows in several reports. | Define execution, review and resolution status separately; reconcile risk aggregation with unresolved severity and deduplicate verification display. Risk NONE may mean no substantiated RISK_IDENTIFIED, not absence of risk. |

Candidate inspection locations in the documented architecture include `contract_analysis/agents/review_schemas.py`, `review_parse.py`, `reviewer.py`, `prompts.py`, `graph/review.py`, `graph/nodes.py`, `graph/routing.py`, `core/state.py`, `graph/merge.py` or the active reducer implementation, `human_review/prepare.py`, `human_review/decisions.py`, `validation/`, `reporting/report.py`, `reporting/status.py`, and `reporting/risks.py`. These are diagnostic targets, not proven faulty files; confirm paths and symbols against the benchmark commit.

### Concrete evidence to reproduce

- **Technology §3.3 vs §9.1, §6.1 vs §9.2, §5.2 vs §9.3:** model notes competing readings but final labels RISK_IDENTIFIED. Human interpretation of the fee discrepancy shares a review ID rendered against an ownership conflict. Check whether review IDs remain stable when findings are revised or reordered.
- **Data §9 vs §13.1:** transfer after payment vs upon delivery regardless of payment. Rule RSK-03 says CLEAR; the conflict is readable and not resolved by the precedence clause. Inspect each initial and correction output.
- **Platform §§1 and 4:** two-hour acknowledgment starting at submission or provider confirmation, expressly unspecified which controls. CMP-03, CMP-05 and OBL-02 say CLEAR. No human review requested. This is the cleanest false-negative regression example.
- **Catalog §§2 and 9:** renewal conflict correctly classified AMBIGUOUS and kept unresolved. Use as a positive contrast.
- **Customer §§6 and 10:** correct ambiguity and citations, but no final verification verdict. Rule notes mention a citation correction. Inspect whether verification entries are removed or omitted when a finding is repaired.
- **Clean GEN-01:** actual names Cedarfield Analytics LLC and Northmere Data Services LLC, recognized in notes but absent from report. Reproduce after each merge.
- **Workflow GEN-03:** visible fictional typed signatures treated as unverified while equivalent documents are CLEAR. Make authentication a global limitation unless there is a specific execution defect or a policy requirement.
- **Field RSK-05:** the contract permits proceedings in Dallas County; the report adds exclusivity and a risk conclusion without a demonstrated disadvantage.

## 6. Runtime and token efficiency

Eleven runs include complete metrics. Equipment Monitoring was supplied as findings only, so no runtime or cost is inferred for it. Times are active seconds, not human waiting times; costs are the application's estimates, not invoices.

| Contract | Seconds | LLM calls | Tools | Input tokens | Output tokens | Est. USD |
|---|---:|---:|---:|---:|---:|---:|
| Technology | 125.71 | 5 | 2 | 134,591 | 32,167 | 0.18426 |
| Clean | 31.83 | 3 | 1 | 104,950 | 9,572 | 0.07919 |
| Data | 117.63 | 6 | 1 | 233,582 | 42,007 | 0.24957 |
| Equipment | N/A | N/A | N/A | N/A | N/A | N/A |
| Field | 32.36 | 2 | 1 | 41,041 | 8,994 | 0.05795 |
| Asset | 61.14 | 4 | 2 | 100,641 | 14,174 | 0.09909 |
| Workflow | 65.05 | 3 | 1 | 67,792 | 15,655 | 0.09468 |
| Records | 37.54 | 3 | 1 | 78,334 | 8,310 | 0.06953 |
| Catalog | 70.10 | 3 | 0 | 97,163 | 23,505 | 0.14538 |
| Platform | 38.69 | 2 | 1 | 40,840 | 8,022 | 0.05342 |
| Inventory | 42.50 | 4 | 1 | 122,721 | 8,742 | 0.07565 |
| Customer | 70.49 | 4 | 1 | 122,744 | 15,401 | 0.10624 |
| **Known total** | **693.03** | **39** | **12** | **1,144,399** | **186,549** | **1.21497** |

Known total tokens: 1,330,948; mean active time: 63.00s; median: 61.14s; average estimated cost: USD 0.11045 per instrumented run. Approximately 86% of recorded tokens are input. No claim about cache hits, reasoning-token breakdown or per-node latency is possible without traces.

Data was the most expensive run despite missing a target. Clean was comparatively fast despite having seven pages. Additional interactions and larger accumulated inputs are plausible contributors; latency/cost causality must be confirmed using per-call request purpose, input/output/cache/reasoning token counts, provider latency, validation feedback and whether each response improved state.

## 7. Recommended improvements

### P0: Fix correctness and state integrity without expanding the graph

1. **Separate semantic dimensions.** Distinguish source evidence validity, interpretation status, commercial exposure, missing material, and human resolution. An ambiguity can be supported as an observed contradiction while its intended meaning is unresolved. Do not overwrite original finding classification merely because a human supplies an operational interpretation.
2. **Define deterministic cross-field invariants.** An unresolved material interpretation conflict cannot be returned as a resolved CLEAR result. A matching review item must reference an existing stable finding ID and the correct issue. Rule rows and finding links must not contradict one another without an explicit aggregation rationale. An unresolved item must map to an unresolved review status under the documented policy.
3. **Preserve state identity.** Require stable finding/review IDs, immutable original evidence, explicit human-decision history, atomic updates and a deterministic merge contract. Validate all link targets before report generation. Test partial updates, reordering, duplicate ID detection, multiple outstanding reviews and mixed accept/leave-unresolved decisions.
4. **Fix report semantics.** Distinguish run completion from analytical completeness and human resolution. If unresolved ambiguity has HIGH severity, expose maximum unresolved severity separately from maximum substantiated commercial-risk severity. Render final canonical verification rows once. Preserve named parties and roles as structured fields and ensure report materialization matches state.

### P1: Improve semantic criteria, not just the JSON schema

- For CMP-02/CMP-03, compare subject, parties, scope, trigger, time, effect and precedence; expressly consider definitions and carve-outs. If two supported readings materially change rights and there is no resolution, use AMBIGUOUS and create a targeted question.
- For OBL-02 and CMP-05, evaluate the starting event, metric, deadline, responsible party and exception separately. A defined term with two different possible trigger events is not CLEAR solely because a definition exists.
- For RSK-01 through RSK-10, require an actual exposure mechanism, affected party and materiality rationale. Clear language can be adverse. Absence of a desired protection is not automatically a risk without meaningful exposure or a policy requirement.
- Establish severity anchors using qualitative impact, likelihood where evidence permits, exposure limits and party perspective. Without a company policy or a known client position, label assumptions, avoid invented legal thresholds and report neutral tradeoffs.
- For MISSING, assess absence from supplied readable pages; distinguish external information needed from contractual ambiguity. Authentication limits should be warnings unless the document has a specific evidence-based defect. For NOT_APPLICABLE, require a positive scope explanation rather than a rule's subject being absent.
- Capture concise evidence-backed reasoning for relevant CLEAR outcomes, including which competing passages were checked. Rule-level reasons are useful for targeted evaluation but should not be treated as proof the model inspected every clause.

### P2: Targeted independent verification only where it adds measurable value

Keep the single logical agent and the initial whole-document review. If necessary, test an independent verifier pass for high-impact unresolved rule categories or a deterministic extraction/check of dates, amounts, trigger phrases and references. The verifier should attempt to identify **omissions**, not merely confirm the first pass's findings. Avoid giving it only the first review's conclusions. Compare against the simpler baseline in controlled experiments. Do not add broad multi-agent fan-out by default.

Bound repair attempts and retain the last valid state; only re-invoke when new actionable information is available. Evaluate delta responses and context reuse without weakening evidence requirements. Collect model request purposes and state diffs to distinguish tool calls, schema repairs, semantic correction, human reassessment and redundant loops.

### P3: Establish a reproducible evaluation framework

- Retain the original key unchanged as a versioned benchmark artifact. Introduce a separate revised key only after domain review, with positive, negative and conditional targets and consistent scoring across shared clauses.
- Fix model, version/commit, prompt/rulebook hashes, effort, PDF hash, company-policy input, tool settings and scripted human responses. Record provider settings and state checkpoint lineage.
- Run each contract at least five times for 60 independent runs. Measure within-document stability, not just across templates. Split development and held-out cases; add new contract families and representative legally trained annotator labels.
- Evaluate issue-wise precision/recall/F1, material issue recall, ambiguity label accuracy, human escalation sensitivity/specificity, severity agreement, citation exactness and semantic support, applicability quality, party identity completeness, merge correctness, latency (median and p95), tokens and cost.
- Compare changes using paired runs on the same inputs and decisions: current baseline vs refined criteria vs independent targeted verification; LangGraph vs native Python only if maintaining identical functionality and checkpoint/human semantics. Choose improvements by measured quality and operational tradeoffs, not architectural complexity.
- Add regression assertions for all observed counterexamples before changing the code. For original 16 targets aim for 16/16 detection on the controlled suite and zero misassociated review IDs. Treat those as engineering regression targets, not claims of generalizable 100% accuracy.

## 8. Interview-ready conclusion

I simplified the original multi-agent design to a single logical reviewer with full-document context, deterministic validation and human intervention. On a 12-document synthetic benchmark, the reviewer detected 14 of 16 predefined issues (87.5% targeted recall) and correctly handled explicit amendments, scoped exceptions and arithmetic defects. However, the extended adjudication exposed substantial inconsistency across identical clauses and incorrect ambiguity labels. A full rulebook and strict schema were not sufficient to guarantee semantic completeness.

I would retain the simpler architecture and improve the semantic decision process, independently evaluate missed material issues, and fix the state/report invariants. I would only add model calls or retrieval when an ablation demonstrates a measurable accuracy benefit relative to cost and latency. LangGraph remains useful for explicitly modeled routing, persisted state and resumable human review, but it is not a prerequisite for these capabilities and it does not solve the semantic problem by itself.

## Appendix: Evidence and reproducibility notes

- Original artifacts: `contract_analysis_golden_set.zip` and `contract_analysis_golden_key.json` (version 1.0).
- Source materials: contract PDFs in the golden archive; final reports pasted in the December 21 evaluation conversation; rule-level exports in document order, identified by timestamps 075324 (clean), 075410 (data), 075448 (technology), 075521 (equipment), 075605 (field), 075642 (asset), 075725 (workflow), 075803 (records), 075907 (catalog), 075942 (platform), 080022 (inventory), 080055 (customer).
- Original target counts and classification matrix are independent of supplemental policy. The supplemental matrix applies a chosen issue threshold across related templates, not a comprehensive legal review. No false-negative estimates outside the enumerated scope or independent human expert agreement are available.
- Exact finding accuracy after human acceptance cannot be evaluated without the pre-interrupt outputs and a fixed expected decision script. Report status and ID issues are observed symptoms; exact code-level root causes need replay or instrumentation.
- Cost, latency, tool calls and token figures are application-reported and exclude Equipment Monitoring due to missing run metrics. Do not compare against another architecture without an equivalent baseline.
- This document is for engineering evaluation, not legal advice or assurance of contractual suitability.
