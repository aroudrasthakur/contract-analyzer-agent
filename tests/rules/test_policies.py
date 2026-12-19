"""Tests for optional company policy loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.core.models import CompanyPolicy, SpecialistRole
from contract_analysis.rules.policies import (
    PolicyLoadError,
    PolicyOutcome,
    load_company_policies,
    load_company_policies_as_core,
)
from contract_analysis.rules.source import BundledRulebookSource


def test_policy_outcome_enum_values() -> None:
    assert {o.value for o in PolicyOutcome} == {
        "PASS",
        "FAIL",
        "UNKNOWN",
        "NOT_APPLICABLE",
    }


def test_load_valid_deterministic_and_semantic_policies(tmp_path: Path) -> None:
    path = tmp_path / "policies.yaml"
    path.write_text(
        """
policies:
  - policy_id: POL-001
    name: Minimum liability cap
    assigned_agent: RSK
    applicable_contract_types:
      - SERVICE_AGREEMENT
    criteria:
      - Liability cap must be at least 500000 USD
    evaluation_type: deterministic
    comparison_field: liability_cap_usd
    operator: gte
    expected_value: 500000
    severity: HIGH
    rationale: Risk tolerance floor
  - policy_id: POL-002
    name: Insurance requirement
    assigned_agent: LEGAL_RISK
    applicable_contract_types:
      - MASTER_SERVICE_AGREEMENT
    criteria:
      - Vendor maintains cyber insurance
    evaluation_type: semantic
    severity: MEDIUM
    rationale: Portfolio standard
""",
        encoding="utf-8",
    )
    policies = load_company_policies(path)
    assert len(policies) == 2
    assert policies[0].operator == "gte"
    assert policies[1].comparison_field is None


def test_policy_loads_without_assigned_agent(tmp_path: Path) -> None:
    path = tmp_path / "no-agent.yaml"
    path.write_text(
        """
policies:
  - policy_id: POL-PAY
    name: Payment period
    applicable_contract_types:
      - SERVICE_AGREEMENT
    criteria:
      - Invoices are payable within 30 days
    evaluation_type: semantic
    severity: MEDIUM
    rationale: Fictional payment-period requirement supplied by the user
    category: payment periods
""",
        encoding="utf-8",
    )
    policies = load_company_policies(path)
    assert len(policies) == 1
    assert policies[0].assigned_agent == SpecialistRole.COMPLETENESS
    core_policies = load_company_policies_as_core(path)
    assert isinstance(core_policies[0], CompanyPolicy)
    assert core_policies[0].category == "payment periods"
    source = BundledRulebookSource()
    loaded = source.load_company_policies(path)
    assert loaded[0].policy_id == "POL-PAY"


@pytest.mark.parametrize(
    "yaml_body,match",
    [
        ("policies: [{}]", "invalid policy"),
        (
            """
policies:
  - policy_id: P1
    name: Bad op
    assigned_agent: FIN
    applicable_contract_types: [LEASE]
    criteria: [x]
    evaluation_type: deterministic
    comparison_field: amount
    operator: eval
    expected_value: 1
    severity: LOW
    rationale: test
""",
            "unsupported operator",
        ),
        (
            """
policies:
  - policy_id: P1
    name: Missing deterministic fields
    assigned_agent: FIN
    applicable_contract_types: [LEASE]
    criteria: [x]
    evaluation_type: deterministic
    severity: LOW
    rationale: test
""",
            "comparison_field",
        ),
        (
            """
policies:
  - policy_id: P1
    name: Semantic with comparison
    assigned_agent: FIN
    applicable_contract_types: [LEASE]
    criteria: [x]
    evaluation_type: semantic
    comparison_field: amount
    severity: LOW
    rationale: test
""",
            "semantic policies must not",
        ),
    ],
)
def test_rejects_invalid_policy_configurations(
    tmp_path: Path, yaml_body: str, match: str
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(PolicyLoadError, match=match):
        load_company_policies(path)


def test_missing_policy_file_raises() -> None:
    with pytest.raises(PolicyLoadError, match="not found"):
        load_company_policies("/nonexistent/policies.yaml")


def test_duplicate_policy_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text(
        """
policies:
  - policy_id: POL-DUP
    name: First
    applicable_contract_types: [LEASE]
    criteria: [Notice must be in writing]
    evaluation_type: semantic
    severity: LOW
    rationale: first copy
  - policy_id: POL-DUP
    name: Second
    applicable_contract_types: [LEASE]
    criteria: [Notice must be in writing]
    evaluation_type: semantic
    severity: LOW
    rationale: second copy
""",
        encoding="utf-8",
    )
    with pytest.raises(PolicyLoadError, match="duplicate policy_id"):
        load_company_policies(path)
