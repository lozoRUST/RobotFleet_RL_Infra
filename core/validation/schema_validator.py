from __future__ import annotations
import dataclasses, hashlib, json

def spec_hash(spec) -> str:
    """Deterministic SHA-256 of any dataclass spec."""
    d = dataclasses.asdict(spec)
    serialized = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()
