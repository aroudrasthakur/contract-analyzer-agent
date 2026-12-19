"""Concrete RulebookSource for the bundled 27-rule book and optional policies."""

from __future__ import annotations

from pathlib import Path

from contract_analysis.core.models import CompanyPolicy, ReviewRule
from contract_analysis.rules.loader import load_general_rules, load_operational_rules
from contract_analysis.rules.policies import load_company_policies_as_core
from contract_analysis.rules.schema import OperationalRule


class BundledRulebookSource:
    """Workstream B implementation of the Phase 1 RulebookSource protocol."""

    def load_general_rules(self) -> list[ReviewRule]:
        """Return every general rule as frozen core.ReviewRule objects."""
        return load_general_rules()

    def load_company_policies(self, path: str | Path) -> list[CompanyPolicy]:
        """Load an optional policy file. Policies are not general-rule substitutes."""
        return load_company_policies_as_core(path)

    def load_operational_rules(self) -> list[OperationalRule]:
        """Return the detailed checklist consumed by the single review agent."""
        return load_operational_rules()
