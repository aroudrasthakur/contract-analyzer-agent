"""Match reported findings to expected issues by evidence, not titles or IDs."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.evaluation.policies import ExpectedIssue


class FindingView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str = ""
    rule_ids: list[str] = Field(default_factory=list)
    title: str = ""
    status: str = ""
    severity: str = ""
    quotes: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    affected_parties: list[str] = Field(default_factory=list)
    citation_matches: list[str] = Field(default_factory=list)
    verification_status: str = ""
    human_resolution: str = ""


class IssueMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str
    finding_ids: list[str] = Field(default_factory=list)
    matched: bool = False
    method: str = ""
    needs_adjudication: bool = False
    reason: str = ""


class MatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matches: list[IssueMatch] = Field(default_factory=list)
    unmatched_issue_ids: list[str] = Field(default_factory=list)
    unmatched_finding_ids: list[str] = Field(default_factory=list)
    duplicate_finding_ids: list[str] = Field(default_factory=list)
    adjudication_required: bool = False


def normalize_quote(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def quotes_overlap(expected: Sequence[str], actual: Sequence[str]) -> bool:
    expected_norm = [normalize_quote(item) for item in expected if normalize_quote(item)]
    actual_norm = [normalize_quote(item) for item in actual if normalize_quote(item)]
    for left in expected_norm:
        for right in actual_norm:
            if left in right or right in left:
                return True
    return False


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError("expected a mapping or Pydantic model")


def finding_view(finding: Any) -> FindingView:
    data = _as_mapping(finding)
    rule_ids: list[str] = []
    if data.get("rule_id"):
        rule_ids.append(str(data["rule_id"]))
    for item in data.get("rule_ids") or []:
        text = str(item)
        if text and text not in rule_ids:
            rule_ids.append(text)
    quotes: list[str] = []
    pages: list[int] = []
    citation_matches: list[str] = []
    for key in ("evidence", "related_evidence", "conflicting_evidence"):
        for item in data.get(key) or []:
            evidence = item if isinstance(item, Mapping) else _as_mapping(item)
            quote = evidence.get("exact_quote")
            if quote:
                quotes.append(str(quote))
            page = evidence.get("page_number")
            if page is not None:
                pages.append(int(page))
            match = evidence.get("citation_match")
            if match is not None:
                citation_matches.append(str(getattr(match, "value", match)))
    status = data.get("status")
    severity = data.get("severity")
    verification = data.get("verification_status")
    resolution = data.get("human_resolution")
    return FindingView(
        finding_id=str(data.get("finding_id") or ""),
        rule_ids=rule_ids,
        title=str(data.get("title") or ""),
        status=str(getattr(status, "value", status) or ""),
        severity=str(getattr(severity, "value", severity) or ""),
        quotes=quotes,
        pages=pages,
        affected_parties=[str(item) for item in data.get("affected_parties") or []],
        citation_matches=citation_matches,
        verification_status=str(getattr(verification, "value", verification) or ""),
        human_resolution=str(getattr(resolution, "value", resolution) or ""),
    )


def collect_findings(report_or_findings: Any) -> list[FindingView]:
    if isinstance(report_or_findings, Sequence) and not isinstance(report_or_findings, (str, bytes, Mapping)):
        views = [finding_view(item) for item in report_or_findings]
    else:
        data = _as_mapping(report_or_findings)
        collected: list[Any] = []
        if data.get("findings"):
            value = data["findings"]
            collected.extend(value.values() if isinstance(value, Mapping) else value)
        else:
            for key in (
                "financial_findings",
                "obligations_findings",
                "legal_risk_findings",
                "lifecycle_findings",
                "completeness_findings",
                "verified_findings",
                "unresolved_findings",
            ):
                collected.extend(data.get(key) or [])
        seen: dict[str, FindingView] = {}
        anonymous: list[FindingView] = []
        for item in collected:
            view = finding_view(item)
            if view.finding_id:
                seen[view.finding_id] = view
            else:
                anonymous.append(view)
        views = [*seen.values(), *anonymous]
    unique: list[FindingView] = []
    seen_ids: set[str] = set()
    for view in views:
        if view.status == "CLEAR":
            continue
        if view.finding_id and view.finding_id in seen_ids:
            continue
        if view.finding_id:
            seen_ids.add(view.finding_id)
        unique.append(view)
    return unique


def match_issues(
    expected: Sequence[ExpectedIssue | Mapping[str, Any]],
    findings: Sequence[Any],
) -> MatchResult:
    """Match one underlying issue once using supporting quotations.

    Titles and generated finding IDs are ignored. If an expected issue has no
    quotations, automated matching is refused and the issue is held for
    adjudication.
    """
    issues = [
        item if isinstance(item, ExpectedIssue) else ExpectedIssue.model_validate(item)
        for item in expected
    ]
    views = [item if isinstance(item, FindingView) else finding_view(item) for item in findings]
    assigned: dict[str, str] = {}
    matches: list[IssueMatch] = []
    unmatched_issues: list[str] = []
    duplicates: list[str] = []
    adjudication = False

    for issue in issues:
        if not issue.quotes:
            matches.append(
                IssueMatch(
                    issue_id=issue.issue_id,
                    matched=False,
                    method="none",
                    needs_adjudication=True,
                    reason="Expected issue has no quotations; semantic matching is not automated.",
                )
            )
            unmatched_issues.append(issue.issue_id)
            adjudication = True
            continue
        candidates = [
            view
            for view in views
            if view.finding_id not in assigned and quotes_overlap(issue.quotes, view.quotes)
        ]
        if not candidates:
            matches.append(
                IssueMatch(
                    issue_id=issue.issue_id,
                    matched=False,
                    method="evidence_overlap",
                    reason="No reported finding shared supporting quotations with this issue.",
                )
            )
            unmatched_issues.append(issue.issue_id)
            continue
        primary = candidates[0]
        assigned[primary.finding_id] = issue.issue_id
        extra_ids = [item.finding_id for item in candidates[1:]]
        for extra in extra_ids:
            assigned[extra] = issue.issue_id
            duplicates.append(extra)
        matches.append(
            IssueMatch(
                issue_id=issue.issue_id,
                finding_ids=[primary.finding_id, *extra_ids],
                matched=True,
                method="evidence_overlap",
                reason="Matched by supporting quotation overlap.",
            )
        )

    unmatched_findings = [
        view.finding_id or f"anonymous-{index}"
        for index, view in enumerate(views)
        if view.finding_id not in assigned
    ]
    if unmatched_findings:
        adjudication = True
    return MatchResult(
        matches=matches,
        unmatched_issue_ids=unmatched_issues,
        unmatched_finding_ids=unmatched_findings,
        duplicate_finding_ids=duplicates,
        adjudication_required=adjudication,
    )
