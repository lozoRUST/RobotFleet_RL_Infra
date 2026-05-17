from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
from core.schemas.specs import ModelCapability

class ModelSourceRef:
    def __init__(self, family: str, uri: str, config_name: str, repo_ref: str, extras: dict):
        self.family = family
        self.uri = uri
        self.config_name = config_name
        self.repo_ref = repo_ref
        self.extras = extras

@runtime_checkable
class ModelSourceAdapter(Protocol):
    name: str
    family: str

    def resolve_source(self, cfg: dict) -> ModelSourceRef: ...
    def inspect_capabilities(self, source: ModelSourceRef) -> ModelCapability: ...
    def load_official_config(self, cfg: dict) -> Any: ...
    def validate_source_version(self, source: ModelSourceRef) -> None: ...
