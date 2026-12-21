# Company policy files

A company policy is optional. When supplied, it is evaluated independently of the 31-rule general review book. A contract provision can be clearly understood and still fail a company requirement.

Pass a YAML file from the terminal:

```powershell
.\.venv\Scripts\python -m contract_analysis analyze C:\path\to\contract.pdf --company-policy C:\path\to\policy.yaml
```

In the web workspace, attach the same YAML on the new-analysis form. The API stores the uploaded file under `.runtime/` with the analysis. Clients never supply a filesystem path.

The loader is `contract_analysis.rules.policies.load_company_policies`. Invalid files fail before review starts.

## File shape

The root must be a mapping with a `policies` list. `company_policies` is accepted as an alias.

```yaml
policies:
  - policy_id: POL-PAY
    name: Payment period ceiling
    applicable_contract_types:
      - SERVICE_AGREEMENT
    criteria:
      - Invoices must be payable within 15 days
    evaluation_type: semantic
    severity: HIGH
    rationale: Treasury requires shorter payment cycles
    category: payment periods
```

Each policy needs:

| Field | Required | Notes |
|-------|----------|-------|
| `policy_id` | yes | Unique in the file. Findings cite this identifier. |
| `name` | yes | Short label. |
| `applicable_contract_types` | yes | One or more contract types listed below. |
| `criteria` | yes | Non-empty list of requirement statements. |
| `evaluation_type` | yes | `semantic` or `deterministic`. |
| `severity` | yes | `NONE`, `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`. |
| `rationale` | yes | Why the requirement exists. |
| `category` | no | Topic label. Defaults to `policy_id`. |
| `assigned_agent` | no | Stored metadata only. Not a dispatch key. |
| `comparison_field` | deterministic only | Fact name compared in code. |
| `operator` | deterministic only | `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, or `contains`. |
| `expected_value` | deterministic only | Value compared against the extracted fact. |

Semantic policies must not set `comparison_field`, `operator`, or `expected_value`. Deterministic policies must set all three.

Unknown fields are rejected. Duplicate `policy_id` values are rejected. YAML tags other than safe YAML are rejected.

## Contract types

`SERVICE_AGREEMENT`, `MASTER_SERVICE_AGREEMENT`, `NON_DISCLOSURE_AGREEMENT`, `LEASE`, `EMPLOYMENT_AGREEMENT`, `PURCHASE_AGREEMENT`, `LICENSE_AGREEMENT`, `SOFTWARE_AS_A_SERVICE_AGREEMENT`, `DISTRIBUTION_AGREEMENT`, `PARTNERSHIP_AGREEMENT`, `HYBRID`, `UNKNOWN`.

## Deterministic example

```yaml
policies:
  - policy_id: POL-CAP
    name: Minimum liability cap
    applicable_contract_types:
      - SERVICE_AGREEMENT
      - MASTER_SERVICE_AGREEMENT
    criteria:
      - Liability cap must be at least 500000 USD
    evaluation_type: deterministic
    comparison_field: liability_cap_usd
    operator: gte
    expected_value: 500000
    severity: HIGH
    rationale: Risk tolerance floor
```

A deterministic policy becomes a structured check of the form `POLICY_CHECK:comparison_field|operator|expected_value`. If the needed fact is missing, the outcome is `UNKNOWN` rather than a guessed pass or fail.

## Outcomes

Each applicable policy is recorded as `PASS`, `FAIL`, `UNKNOWN`, or `NOT_APPLICABLE`. Every outcome cites contractual evidence, the policy requirement, and the reasoning. The general rulebook does not invent payment periods, liability caps, or other thresholds that the supplied policy does not state.
