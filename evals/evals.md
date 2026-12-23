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

## Reproducible harness

The evaluation harness lives in `contract_analysis/evaluation/` and uses the existing `start_analysis` / `resume_analysis` entry points. It does not implement a separate review pipeline.

Original and expanded scoring policies are stored separately:

- [policies/original_v1.json](./policies/original_v1.json): 16 targeted issues. Reports original targeted recall. Does not treat unmatched additional findings as precision errors.
- [policies/expanded_v1.json](./policies/expanded_v1.json): 34 issues after adding the adjudicated liability and notice targets. Reports expanded precision, recall and F1.

Policy files are scoring metadata. They do not replace expected findings. Supply a golden key with issue quotations when scoring. The harness matches findings by underlying issue and supporting evidence, not titles or generated finding IDs. One issue is counted once even when several rule IDs apply. Additional findings are written to an adjudication queue and are neither automatic true positives nor automatic false positives. True-negative issue counts are omitted because the candidate issue universe is not exhaustive.

The figures in **Results** are the previously documented baseline. They are not new measurements from this harness.

Golden-set PDFs are local benchmark artifacts and are gitignored. Place them in `evals/contract_analysis_golden_set/` before a live run. Live runs call the configured model API.

```powershell
.\.venv\Scripts\python -m contract_analysis.evaluation run --contracts all --repeats 1 --model gpt-5.4-mini --reasoning-effort low --human-scenario leave_unresolved --policy original --output-dir .runtime/evals
.\.venv\Scripts\python -m contract_analysis.evaluation run --contracts ambiguous_technology_services_agreement --repeats 5 --human-scenario accept_first_listed --policy expanded
.\.venv\Scripts\python -m contract_analysis.evaluation score --run-dir .runtime/evals/RUN_ID --golden-key PATH_TO_GOLDEN_KEY.json --policy original
.\.venv\Scripts\python -m contract_analysis.evaluation compare .runtime/evals/RUN_A .runtime/evals/RUN_B
.\.venv\Scripts\python -m contract_analysis.evaluation adjudicate --queue PATH_TO_QUEUE.json --labels PATH_TO_LABELS.json --output PATH_TO_UPDATED_QUEUE.json
```

Each run writes a new directory under `.runtime/evals/` and records git commit, dirty-tree status, model, reasoning effort, prompt hash, rulebook hash, schema fingerprint, document hash, human-decision scenario and evaluation policy version. Independent repeats use unique analysis IDs and separate checkpoint sessions.

Human scenarios:

- `non_interactive`: stop at the first interrupt and keep the checkpoint.
- `leave_unresolved`: resume with `LEAVE_UNRESOLVED` for every pending item.
- `accept_first_listed`: accept the first listed interpretation when one exists.

The harness preserves initial reviewer findings, pre-human classifications, final post-human classifications, submitted decisions and deliberately unresolved items. A later human interpretation change is not scored as though it were necessarily an initial detection error.

Automated tests mock analysis entry points and do not call OpenAI:

```powershell
.\.venv\Scripts\python -m pytest tests/evaluation -q
```

## Limitations

This is a manually adjudicated synthetic benchmark, not an attorney-validated dataset. One run per contract measures cross-document consistency, not repeatability. Human decisions were interactive, not scripted. Final reasoning exports show semantic and reporting discrepancies but cannot establish exact retry or state-merge root causes without intermediate traces. Reported 100% rule coverage does not establish 100% issue detection.

The original golden-key JSON is not stored in this repository. Scoring therefore requires an externally supplied key with expected issue quotations. Semantic matches that cannot be established from quotation overlap remain in the adjudication queue. Production `ContractReport` does not currently expose a dedicated pre-human snapshot, structured party list, or cached/reasoning token fields; the harness records those gaps from public state and metrics when available.
