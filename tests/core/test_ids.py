from __future__ import annotations

from contract_analysis.core.ids import sha256_bytes, stable_id


def test_sha256_bytes_known_vector() -> None:
    import hashlib

    payload = b"contract clause sample"
    digest = sha256_bytes(payload)
    assert len(digest) == 64
    assert digest == hashlib.sha256(payload).hexdigest()


def test_stable_id_deterministic() -> None:
    a = stable_id("chunk", "doc", 1, "section-a")
    b = stable_id("chunk", "doc", 1, "section-a")
    c = stable_id("chunk", "doc", 1, "section-b")
    assert a == b
    assert a != c
    assert a.startswith("chunk_")
    assert len(a.split("_", 1)[1]) == 16