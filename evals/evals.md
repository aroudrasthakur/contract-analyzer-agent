# Evaluation Procedure

## Evaluation Configuration

| Component                                       | Model           | Reasoning Effort |
| ----------------------------------------------- | --------------- | ---------------- |
| Contract analysis agent                         | GPT-5.4-mini    | Low              |
| Synthetic dataset and golden key generation     | ChatGPT 6.2-Sol | Medium           |
| Finding adjudication and reasoning verification | ChatGPT 6.2-Sol | Medium           |

## Dataset

The benchmark contracts are stored in [contract_analysis_golden_set](./contract_analysis_golden_set/).

- 12 synthetic contracts, 33 pages, 31 review rules.
- 16 predefined findings: 9 ambiguities, 4 commercial/financial risks and 3 missing-information issues. Four contracts have no predefined findings.
- Cases cover conflicting provisions, arithmetic discrepancies, missing exhibits, legitimate exceptions, explicit precedence, unfavorable but clear terms and clean controls.

The golden key was created before evaluation, with expected findings, relevant rule IDs, classifications, evidence and human-review expectations. The key is intended for scoring only, not reviewer input.

## Procedure

1. **Execute:** Analyze each PDF independently using the existing single-agent pipeline and general rulebook. One run per contract was performed. Where requested, human review decisions were submitted and recorded.
2. **Collect:** Capture final findings, citations, classifications, rule coverage, human decisions, completion status, token usage, latency and estimated cost. Export each rule's applicability decision, classification and reasoning notes.
3. **Match:** Compare reported findings with the golden key by underlying issue and supporting evidence, not exact title or finding ID. Count one issue once, even when it maps to several rules.
4. **Cross-check:** Compare the original PDF, golden expectation, final finding and corresponding rule-level reasoning.

   | Cross-check                         | What it verifies                                                     |
   | ----------------------------------- | -------------------------------------------------------------------- |
   | PDF vs finding                      | Evidence and substantive correctness                                 |
   | Gold vs finding                     | Missed issues, extra findings and classification                     |
   | Rule reasoning vs PDF               | Whether the reviewer identified and interpreted the relevant clauses |
   | Rule reasoning vs final report      | Classification, finding association and reporting consistency        |
   | Equivalent clauses across contracts | Consistency of risk detection and severity                           |

5. **Adjudicate:** Review additional findings instead of automatically counting them as false positives. Expand the scoring policy consistently across equivalent clauses, including cases the agent missed. Preserve original and expanded results separately.
6. **Score:** Calculate precision (TP / reported findings), recall (TP / expected findings), F1, classification accuracy and operational metrics. Separate issue detection from correct classification and human escalation.

## Results

| Metric                   |        Result |
| ------------------------ | ------------: |
| Original targeted recall | 14/16 = 87.5% |
| Expanded precision       | 21/24 = 87.5% |
| Expanded recall          | 21/34 = 61.8% |
| Expanded F1              |         72.4% |
| Rule rows returned       |       372/372 |

Expanded scoring includes 18 additional liability and notice targets; 7 were detected. Of 24 total reported findings, 2 were rejected and 1 was indeterminate (counted as a non-match in strict precision).

## Limitations

This is a manually adjudicated synthetic benchmark, not an attorney-validated dataset. One run per contract measures cross-document consistency, not repeatability. Human decisions were interactive, not scripted. Final reasoning exports show semantic and reporting discrepancies but cannot establish exact retry or state-merge root causes without intermediate traces. Reported 100% rule coverage does not establish 100% issue detection.
