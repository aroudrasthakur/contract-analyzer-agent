"""Clause / section identifier lookups with canonical aliases."""

from __future__ import annotations

import re

from contract_analysis.core.models import ClauseChunk

_SECTION_NUM = r"\d+(?:\.\d+)*(?:\([a-zA-Z0-9]+\))?"
_ROMAN = r"(?i:[IVXLCDM]+)"
_CANONICAL_PATTERNS = [
    re.compile(rf"^\s*(?:section|§)\s*({_SECTION_NUM})\s*$", re.IGNORECASE),
    re.compile(rf"^\s*(?:article)\s+({_ROMAN}|{_SECTION_NUM})\s*$", re.IGNORECASE),
    re.compile(rf"^({_SECTION_NUM})$"),
    re.compile(rf"^({_ROMAN})$", re.IGNORECASE),
    re.compile(r"^\s*(schedule|appendix|exhibit)\s+([A-Z0-9]+)\s*$", re.IGNORECASE),
]


def canonicalize_section_id(section_id: str) -> set[str]:
    """Return normalized lookup keys for a user-supplied section reference."""
    raw = section_id.strip()
    keys: set[str] = {raw, raw.lower()}

    for pattern in _CANONICAL_PATTERNS:
        m = pattern.match(raw)
        if not m:
            continue
        if m.lastindex and m.lastindex >= 2:
            label = m.group(1).title()
            keys.add(f"{label} {m.group(2)}")
            keys.add(f"{label} {m.group(2)}".lower())
        else:
            fragment = m.group(1)
            if re.fullmatch(_ROMAN, fragment, re.IGNORECASE):
                keys.add(fragment.upper())
            else:
                keys.add(fragment)
    return keys


def register_chunk_aliases(
    chunk: ClauseChunk,
    section_map: dict[str, list[str]],
) -> None:
    """Index a chunk under its section_id and common alias forms."""
    aliases = set(canonicalize_section_id(chunk.section_id))
    aliases.add(chunk.section_id)
    for alias in aliases:
        section_map.setdefault(alias, [])
        if chunk.chunk_id not in section_map[alias]:
            section_map[alias].append(chunk.chunk_id)