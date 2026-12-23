"""Load evaluation-owned scoring policies and optional golden keys.

Policy files describe how scores are computed. They do not invent expected
findings. Callers supply expected issues through a golden-key file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field

EVALUATION_POLICY_ORIGINAL = "original-v1"
EVALUATION_POLICY_EXPANDED = "expanded-v1"

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_DIR = _REPO_ROOT / "evals" / "policies"
DEFAULT_DATASET_DIR = _REPO_ROOT / "evals" / "contract_analysis_golden_set"
DEFAULT_MANIFEST_PATH = DEFAULT_DATASET_DIR / "manifest.json"
DEFAULT_GOLDEN_KEY_CANDIDATES = (
    _REPO_ROOT / "evals" / "contract_analysis_golden_key.json",
    _REPO_ROOT / "evals" / "golden_key.json",
)


class EvaluationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    policy_version: str
    display_name: str
    dataset: str
    dataset_version: str
    expected_issue_count: int
    exhaustive_issue_universe: bool = False
    compute_precision: bool = False
    compute_recall: bool = True
    compute_f1: bool = False
    matching: dict[str, Any] = Field(default_factory=dict)
    additional_findings: dict[str, Any] = Field(default_factory=dict)
    true_negatives: dict[str, Any] = Field(default_factory=dict)
    documented_historical_baseline: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class ExpectedIssue(BaseModel):
    """One caller-supplied expected contractual issue."""

    model_config = ConfigDict(extra="allow")

    issue_id: str
    document: str = ""
    rule_ids: list[str] = Field(default_factory=list)
    expected_status: str = ""
    expected_severity: str = ""
    quotes: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    material: bool = True
    genuine_ambiguity: bool = False
    expected_parties: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    policy_scope: str = "original"


def repo_root() -> Path:
    return _REPO_ROOT


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_policy(policy: str | Path, *, policy_dir: Path | None = None) -> EvaluationPolicy:
    """Load ``original``, ``expanded``, a policy version, or an explicit path."""
    directory = policy_dir or DEFAULT_POLICY_DIR
    if isinstance(policy, Path) or str(policy).endswith(".json"):
        path = Path(policy)
    else:
        key = str(policy).strip().lower()
        aliases = {
            "original": "original_v1.json",
            "original-v1": "original_v1.json",
            "expanded": "expanded_v1.json",
            "expanded-v1": "expanded_v1.json",
        }
        filename = aliases.get(key)
        if filename is None:
            raise ValueError(f"unknown evaluation policy {policy!r}")
        path = directory / filename
    raw = load_json(path)
    known = set(EvaluationPolicy.model_fields)
    payload = {key: raw[key] for key in known if key in raw and key != "extra"}
    extra = {key: value for key, value in raw.items() if key not in known}
    payload["extra"] = extra
    return EvaluationPolicy.model_validate(payload)


def load_dataset_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or DEFAULT_MANIFEST_PATH
    data = load_json(manifest_path)
    if not isinstance(data, dict) or "contracts" not in data:
        raise ValueError("dataset manifest must contain a contracts list")
    return data


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _quotes_from_issue(raw: Mapping[str, Any]) -> list[str]:
    quotes: list[str] = []
    for key in ("quotes", "evidence_quotes", "expected_quotes"):
        for item in _as_list(raw.get(key)):
            if item:
                quotes.append(str(item))
    for item in _as_list(raw.get("evidence")):
        if isinstance(item, Mapping) and item.get("exact_quote"):
            quotes.append(str(item["exact_quote"]))
        elif isinstance(item, str) and item.strip():
            quotes.append(item)
    return quotes


def normalize_expected_issue(raw: Mapping[str, Any], *, default_document: str = "") -> ExpectedIssue:
    rule_ids = [str(item) for item in _as_list(raw.get("rule_ids") or raw.get("rule_id")) if item]
    status = str(raw.get("expected_status") or raw.get("status") or "")
    genuine = bool(raw.get("genuine_ambiguity")) or status == "AMBIGUOUS"
    issue_id = str(raw.get("issue_id") or raw.get("id") or "")
    if not issue_id:
        raise ValueError("expected issue requires issue_id")
    return ExpectedIssue(
        issue_id=issue_id,
        document=str(raw.get("document") or raw.get("file") or default_document),
        rule_ids=rule_ids,
        expected_status=status,
        expected_severity=str(raw.get("expected_severity") or raw.get("severity") or ""),
        quotes=_quotes_from_issue(raw),
        pages=[int(page) for page in _as_list(raw.get("pages") or raw.get("page_numbers")) if page],
        material=bool(raw.get("material", True)),
        genuine_ambiguity=genuine,
        expected_parties=[str(item) for item in _as_list(raw.get("expected_parties") or raw.get("parties"))],
        requires_human_review=bool(raw.get("requires_human_review", genuine)),
        policy_scope=str(raw.get("policy_scope") or raw.get("scope") or "original"),
    )


def load_golden_key(path: Path | None = None) -> dict[str, Any] | None:
    """Load an externally supplied golden key. Does not invent expected issues."""
    candidates = [path] if path is not None else list(DEFAULT_GOLDEN_KEY_CANDIDATES)
    for candidate in candidates:
        if candidate is None:
            continue
        if candidate.is_file():
            data = load_json(candidate)
            if not isinstance(data, dict):
                raise ValueError("golden key must be a JSON object")
            data["_source_path"] = str(candidate)
            return data
    if path is not None:
        raise FileNotFoundError(f"golden key not found: {path}")
    return None


def expected_issues_from_key(
    key: Mapping[str, Any] | None,
    *,
    policy_id: str,
    document: str | None = None,
) -> list[ExpectedIssue]:
    """Extract expected issues for one policy. Missing keys yield an empty list."""
    if not key:
        return []
    collected: list[Mapping[str, Any]] = []
    if policy_id in {"expanded", "expanded-v1"}:
        for field in ("expanded_issues", "issues", "expected_findings", "findings"):
            value = key.get(field)
            if isinstance(value, list):
                collected.extend(item for item in value if isinstance(item, Mapping))
                break
        original = key.get("original_issues")
        if isinstance(original, list) and not collected:
            collected.extend(item for item in original if isinstance(item, Mapping))
        supplemental = key.get("supplemental_issues") or key.get("expanded_only_issues")
        if isinstance(supplemental, list):
            collected.extend(item for item in supplemental if isinstance(item, Mapping))
    else:
        for field in ("original_issues", "issues", "expected_findings", "findings"):
            value = key.get(field)
            if isinstance(value, list):
                collected.extend(item for item in value if isinstance(item, Mapping))
                break
    documents = key.get("documents") or key.get("contracts")
    if not collected and isinstance(documents, list):
        for entry in documents:
            if not isinstance(entry, Mapping):
                continue
            filename = str(entry.get("file") or entry.get("document") or "")
            nested = entry.get("issues") or entry.get("expected_findings") or entry.get("findings") or []
            for item in nested:
                if isinstance(item, Mapping):
                    merged = dict(item)
                    merged.setdefault("document", filename)
                    collected.append(merged)
    issues = [normalize_expected_issue(item) for item in collected]
    if policy_id in {"original", "original-v1"}:
        issues = [item for item in issues if item.policy_scope in {"", "original"}]
    if document:
        issues = [item for item in issues if not item.document or item.document == document]
    return issues
