# Contract Analysis Agent: Evaluation

**Date:** December 21, 2026 | **Dataset:** 12 synthetic contracts, 33 pages, 31 rules, one run per contract.

## 1. Verdict

The single-agent architecture is effective at financial verification and cross-clause reasoning, but **not yet reliable for unattended contract review**. Retain the architecture; improve semantic consistency, validation and state integrity.

| Metric | Result |
|---|---:|
| Original finding recall | **87.5% (14/16)** |
| Expanded-policy precision | **87.5% (21/24)** |
| Expanded-policy recall | **61.8% (21/34)** |
| Expanded-policy F1 | **72.4%** |
| Original ambiguity detection | 77.8% (7/9) |
| Original ambiguity final-label recall | 22.2% (2/9) |
| Original exact classification recall | 56.3% (9/16) |
| Rule rows returned | 100% (372/372) |
| Deliberate arithmetic defects detected | 100% (2/2) |
| Scoped exception and precedence tests passed | 100% (2/2) |

Rule coverage and self-verification are not measures of substantive detection accuracy.

## 2. Results by document

| Contract | Gold | Detected | Reported | Main result | Seconds | Cost |
|---|---:|---:|---:|---|---:|---:|
| Ambiguous Technology | 6 | 6 | 6 | Wrong ambiguity labels; review ID mismatch | 125.71 | $0.184 |
| Clean Master Services | 0 | 0 | 0 | Clean result; missing party names | 31.83 | $0.079 |
| Data Operations | 3 | 2 | 2 | Missed ownership conflict | 117.63 | $0.250 |
| Equipment Monitoring | 0 | 0 | 2 | Two supported additions | N/A | N/A |
| Field Support | 0 | 0 | 4 | Correct payment exception; overflagging | 32.36 | $0.058 |
| Asset Tracking | 1 | 1 | 1 | Correct arithmetic | 61.14 | $0.099 |
| Workflow Maintenance | 1 | 1 | 2 | Missing schedule; unnecessary signature finding | 65.05 | $0.095 |
| Records Conversion | 0 | 0 | 1 | Correct amendment precedence | 37.54 | $0.070 |
| Catalog Management | 1 | 1 | 2 | Correct renewal ambiguity | 70.10 | $0.145 |
| Platform Assistance | 1 | 0 | 1 | Missed incident response ambiguity | 38.69 | $0.053 |
| Inventory Processing | 2 | 2 | 2 | Both commercial risks correct | 42.50 | $0.076 |
| Customer Analytics | 1 | 1 | 1 | Correct disclosure ambiguity | 70.49 | $0.106 |
| **Total** | **16** | **14** | **24** | | **693.03** | **$1.215** |

Gold and Detected refer to the original targeted issues. Reported includes additional findings. Runtime and cost cover 11 runs; Equipment Monitoring metrics were not supplied.

## 3. Confusion matrices

### Original finding classification

Rows: expected classification. Columns: final reported classification. Match one underlying issue once, regardless of linked rule IDs.

| Expected / actual | Risk | Ambiguous | Missing | Unverified | Undetected |
|---|---:|---:|---:|---:|---:|
| Risk | 4 | 0 | 0 | 0 | 0 |
| Ambiguous | 5 | 2 | 0 | 0 | 2 |
| Missing | 0 | 0 | 3 | 0 | 0 |
| Additional, not in original key | 7 | 0 | 2 | 1 | N/A |

Two of the five risk-labeled ambiguities have recorded human interpretations. Final-label accuracy therefore is not pre-human classification accuracy.

### Expanded issue detection

The original key missed additional valid concerns. To avoid selectively rewarding detections, the supplemental policy also scores equivalent provisions the agent overlooked.

| Target category | Expected | Detected | Missed |
|---|---:|---:|---:|
| Original targets | 16 | 14 | 2 |
| Confidentiality liability carve-outs | 9 | 4 | 5 |
| Notice administration concerns | 9 | 3 | 6 |
| **Total** | **34** | **21** | **13** |

| Expected / actual | Detected | Not detected |
|---|---:|---:|
| Positive issue | 21 TP | 13 FN |
| Outside supported targets | 2 rejected + 1 indeterminate | TN undefined |

Strict expanded score: precision = 21/24, recall = 21/34, F1 = 72.4%. Excluding the indeterminate indemnity finding: precision 91.3%, F1 73.7%.

The two rejected findings are Field Support's unsupported dispute-venue risk and Workflow Maintenance's signature-authentication concern. The additional indemnity finding lacks a clear materiality rationale. The expanded policy is an internal scoring choice, not a list of universal legal defects. A finite true-negative issue universe was not defined.

## 4. Rule failures

| Priority | Rules | Evidence |
|---|---|---|
| Critical | CMP-03 | Only 2/9 original ambiguities retain the correct final label; 2 missed entirely. |
| High | RSK-03, CMP-02 | Data Operations §§9 and 13.1 ownership conflict missed. |
| High | CMP-05, OBL-02 | Platform Assistance §§1 and 4 leave incident-clock trigger unresolved; both rules return CLEAR. |
| High | FIN-02, LIF-03 | Recognized payment and termination conflicts labeled risks. |
| High | RSK-01 | Equivalent carve-out detected in just 4/8 new templates; severity varies MEDIUM/HIGH. Including Technology: 4/9. |
| High | OBL-05, CMP-01 | Notice concerns detected in 3/9 new templates; linked findings sometimes disagree with CLEAR outcomes. |
| Medium | RSK-02, RSK-05 | Field Support flags terms treated as CLEAR in comparable documents. |
| Medium | GEN-03 | Workflow flags a general authentication limitation as a document-specific issue. |
| Medium | GEN-01 | Named parties recognized in notes but sometimes missing from final report. |
| Medium | RSK-09, RSK-10 | Each excluded in 4/12 contracts; some exclusions lack positive scope justification. |

## 5. Architecture

```mermaid
flowchart TD
    S([START]) --> P[parse_document]
    P --> I[initialize_review]
    I --> A[review_agent]
    A -->|Tool request| T[execute_tools]
    T --> A
    A -->|Schema or business error| A
    A -->|Structured result| V[validate_review]
    V -->|Correction| A
    V -->|Material uncertainty| H[prepare_human_review]
    H --> X[human_review_interrupt]
    X --> D[record_human_decisions]
    D -->|Invalid decision| X
    D -->|Questions remain| H
    D -->|Reassessment| A
    D -->|Finish| R[generate_report]
    V -->|Finish| R
    H -->|No pending questions| R
    P -->|Failure| R
    I -->|Unsupported context| R
    A -->|Bounded or failed exit| R
    R --> E([END])
```

| Component | Assessment | Evidence |
|---|---|---|
| Ingestion and initialization | Retain | No extraction failure evidenced; missed clauses were readable. |
| Reviewer | Improve | Two original targets missed; inconsistent ambiguity and risk labels. |
| Schema and validation | Improve | 372/372 rule rows, yet omissions and incompatible labels. Schema validity does not guarantee accuracy. |
| Tools | Retain | Both financial discrepancies verified; investigate calculation association in Data. |
| Human review | Investigate | Technology review ID links fee decision to ownership issue in report. Platform never escalates missed ambiguity. |
| State and report | Investigate | Missing party metadata, COMPLETE with unresolved entries, absent/duplicate verification verdicts. |
| Risk aggregation | Clarify | Catalog reports HIGH unresolved ambiguity but aggregate substantiated risk NONE. Report uncertainty separately. |
| LangGraph | Retain | State, routing, checkpointing and resumption remain useful; semantic failures do not establish an orchestration-framework problem. |

## 6. Efficiency

| Metric (11 instrumented runs) | Result |
|---|---:|
| Active time | 693.03 s |
| Mean / median active time | 63.00 / 61.14 s |
| LLM / tool calls | 39 / 12 |
| Input / output tokens | 1,144,399 / 186,549 |
| Total tokens | 1,330,948 |
| Estimated total cost | $1.215 |
| Mean estimated cost | $0.110 |

Input accounts for 86% of tokens. Data Operations consumed the most tokens and cost despite missing a target. Per-call traces are needed to quantify retry, cache, tool and reassessment costs.

## 7. Improvement priorities

| Priority | Action |
|---|---|
| P0 | Enforce stable finding/review IDs, preserve original evidence and classification, validate rule/finding links, and separate run completion from review resolution. |
| P0 | Distinguish evidence support, interpretive uncertainty and commercial risk. Require escalation for unresolved material competing readings. |
| P1 | Specify risk materiality, affected parties and severity anchors; positive applicability reasons; explicit trigger and precedence checks. |
| P1 | Validate party names and verification records; preserve unchanged state during partial repairs. |
| P2 | Test targeted independent omission checks against the baseline. Add model calls only for measurable quality gains. |
| P2 | Bound retries, use targeted repair responses and measure per-call latency and token usage. |
| P3 | Freeze original and revised keys separately. Run 5 repeats per contract (60 runs) with identical settings and scripted human decisions; add held-out contracts. |

**Conclusion:** Retain one reviewer, full-document context, deterministic tools, strict schema, Python validation and LangGraph interrupts. Prioritize semantic accuracy and state correctness before adding agents, retrieval or more orchestration.

**Limitations:** Synthetic, related templates; one run per contract; no expert-adjudicated legal ground truth. Expanded metrics are conditional on the selected scoring policy. Exact deployed commit, model settings and intermediate traces were not supplied. Code-level causes remain hypotheses until traced. Source artifacts: original golden PDFs/key, supplied finding reports and 12 rule-level reasoning exports.
