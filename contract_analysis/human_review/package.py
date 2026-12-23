"""Richer human-review packages serialized into frozen HumanReviewItem fields."""

from __future__ import annotations

from dataclasses import dataclass, field

from contract_analysis.core.models import (
    Confidence,
    Evidence,
    HumanResolutionStatus,
    HumanReviewItem,
    IssueType,
    Severity,
)

_META_PREFIXES = (
    "severity:",
    "confidence:",
    "resolution:",
    "pages:",
    "parties:",
    "question:",
    "additional:",
    "interp:",
    "analysis:",
)


@dataclass
class InterpretationOption:
    """One plausible reading of an unresolved contractual question."""

    text: str
    evidence: list[Evidence] = field(default_factory=list)
    consequences: str = ""


@dataclass
class ReviewPackage:
    """
    Workstream E review package.

    Core HumanReviewItem cannot grow new fields. This structure is serialized
    into the frozen item and reconstructed for terminal display and decisions.
    """

    review_id: str
    related_finding_ids: list[str]
    related_rule_ids: list[str]
    issue_type: IssueType
    title: str
    explanation: str
    evidence: list[Evidence]
    related_sections: list[str]
    page_numbers: list[int]
    affected_parties: list[str]
    interpretations: list[InterpretationOption]
    additional_information: list[str]
    question: str
    severity: Severity
    confidence: Confidence
    resolution_status: HumanResolutionStatus
    investigations_performed: list[str] = field(default_factory=list)
    implications: str = ""
    recommended_action: str = ""
    analysis_id: str = ""

    def to_review_item(self) -> HumanReviewItem:
        return HumanReviewItem(
            review_id=self.review_id,
            related_finding_ids=list(self.related_finding_ids),
            related_rule_ids=list(self.related_rule_ids),
            issue_type=self.issue_type,
            title=self.title,
            explanation=self.explanation,
            evidence=list(self.evidence),
            related_sections=list(self.related_sections),
            investigations_performed=_encode_investigations(self),
            alternative_interpretations=[opt.text for opt in self.interpretations],
            implications=self.implications or _implications_text(self),
            recommended_action=self.recommended_action or self.question,
        )


def package_from_review_item(item: HumanReviewItem) -> ReviewPackage:
    """Rebuild a ReviewPackage from a frozen HumanReviewItem."""
    meta = _decode_investigations(item.investigations_performed)
    interpretations = _decode_interpretations(
        item.alternative_interpretations,
        meta.get("interp_lines") or [],
        item.evidence,
    )
    pages = meta.get("pages") or sorted({ev.page_number for ev in item.evidence})
    question = meta.get("question") or item.recommended_action
    return ReviewPackage(
        review_id=item.review_id,
        related_finding_ids=list(item.related_finding_ids),
        related_rule_ids=list(item.related_rule_ids),
        analysis_id=str(meta.get("analysis") or ""),
        issue_type=item.issue_type,
        title=item.title,
        explanation=item.explanation,
        evidence=list(item.evidence),
        related_sections=list(item.related_sections),
        page_numbers=pages,
        affected_parties=meta.get("parties") or [],
        interpretations=interpretations,
        additional_information=meta.get("additional") or [],
        question=question,
        severity=_enum_or(Severity, meta.get("severity"), Severity.MEDIUM),
        confidence=_enum_or(Confidence, meta.get("confidence"), Confidence.LOW),
        resolution_status=_enum_or(
            HumanResolutionStatus,
            meta.get("resolution"),
            HumanResolutionStatus.PENDING,
        ),
        investigations_performed=[
            line
            for line in item.investigations_performed
            if not line.startswith(_META_PREFIXES) and not line.startswith("interp:")
        ],
        implications=item.implications,
        recommended_action=item.recommended_action,
    )


def _encode_investigations(package: ReviewPackage) -> list[str]:
    lines = [
        f"severity:{package.severity.value}",
        f"confidence:{package.confidence.value}",
        f"resolution:{package.resolution_status.value}",
        f"pages:{','.join(str(p) for p in package.page_numbers)}",
        f"parties:{'; '.join(package.affected_parties)}",
        f"question:{package.question}",
    ]
    if package.analysis_id:
        lines.append(f"analysis:{package.analysis_id}")
    for info in package.additional_information:
        lines.append(f"additional:{info}")
    for index, option in enumerate(package.interpretations, start=1):
        evidence_bits = [
            f"p.{ev.page_number}:{ev.start_offset}-{ev.end_offset}"
            for ev in option.evidence
        ]
        lines.append(
            "interp:"
            f"{index}|{option.text}|{option.consequences}|{','.join(evidence_bits)}"
        )
    for step in package.investigations_performed:
        if step not in lines:
            lines.append(step)
    return lines


def _decode_investigations(lines: list[str]) -> dict[str, object]:
    meta: dict[str, object] = {
        "additional": [],
        "interp_lines": [],
        "parties": [],
        "pages": [],
    }
    additional: list[str] = []
    interp_lines: list[str] = []
    for line in lines:
        if line.startswith("severity:"):
            meta["severity"] = line.split(":", 1)[1]
        elif line.startswith("confidence:"):
            meta["confidence"] = line.split(":", 1)[1]
        elif line.startswith("resolution:"):
            meta["resolution"] = line.split(":", 1)[1]
        elif line.startswith("pages:"):
            raw = line.split(":", 1)[1]
            meta["pages"] = [int(p) for p in raw.split(",") if p.strip().isdigit()]
        elif line.startswith("parties:"):
            raw = line.split(":", 1)[1].strip()
            meta["parties"] = [p.strip() for p in raw.split(";") if p.strip()]
        elif line.startswith("question:"):
            meta["question"] = line.split(":", 1)[1]
        elif line.startswith("analysis:"):
            meta["analysis"] = line.split(":", 1)[1]
        elif line.startswith("additional:"):
            additional.append(line.split(":", 1)[1])
        elif line.startswith("interp:"):
            interp_lines.append(line)
    meta["additional"] = additional
    meta["interp_lines"] = interp_lines
    return meta


def _decode_interpretations(
    texts: list[str],
    interp_lines: list[str],
    fallback_evidence: list[Evidence],
) -> list[InterpretationOption]:
    by_index: dict[int, InterpretationOption] = {}
    for line in interp_lines:
        payload = line.split(":", 1)[1]
        parts = payload.split("|", 3)
        if len(parts) < 2:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        text = parts[1]
        consequences = parts[2] if len(parts) > 2 else ""
        evidence = _evidence_from_bits(parts[3] if len(parts) > 3 else "", fallback_evidence)
        by_index[index] = InterpretationOption(
            text=text, evidence=evidence, consequences=consequences
        )
    options: list[InterpretationOption] = []
    for index, text in enumerate(texts, start=1):
        existing = by_index.get(index)
        if existing is not None:
            options.append(
                InterpretationOption(
                    text=text,
                    evidence=existing.evidence or list(fallback_evidence),
                    consequences=existing.consequences,
                )
            )
        else:
            options.append(
                InterpretationOption(
                    text=text,
                    evidence=list(fallback_evidence),
                    consequences="",
                )
            )
    return options


def _evidence_from_bits(raw: str, fallback: list[Evidence]) -> list[Evidence]:
    if not raw.strip():
        return list(fallback)
    wanted: set[tuple[int, int, int]] = set()
    for bit in raw.split(","):
        bit = bit.strip()
        if not bit.startswith("p.") or ":" not in bit or "-" not in bit:
            continue
        page_part, offsets = bit[2:].split(":", 1)
        start_s, end_s = offsets.split("-", 1)
        try:
            wanted.add((int(page_part), int(start_s), int(end_s)))
        except ValueError:
            continue
    matched = [
        ev
        for ev in fallback
        if (ev.page_number, ev.start_offset, ev.end_offset) in wanted
    ]
    return matched or list(fallback)


def _implications_text(package: ReviewPackage) -> str:
    parts = [opt.consequences for opt in package.interpretations if opt.consequences]
    return " ".join(parts)


def _enum_or(enum_cls, value: object, default):
    if value is None:
        return default
    try:
        return enum_cls(str(value))
    except ValueError:
        return default
