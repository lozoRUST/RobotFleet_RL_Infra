from __future__ import annotations
import importlib
from dataclasses import dataclass
from typing import Any

@dataclass
class ModelAdapterStack:
    family: str
    source: Any
    observation_codec: Any
    action_codec: Any
    data_bridge: Any
    training_bridge: Any
    checkpoint_codec: Any

def _load_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

class ModelRegistry:
    @staticmethod
    def create(cfg: dict) -> ModelAdapterStack:
        stack_cfg = cfg["adapter_stack"]
        return ModelAdapterStack(
            family=cfg["family"],
            source=_load_class(stack_cfg["source"])(),
            observation_codec=_load_class(stack_cfg["observation_codec"])(),
            action_codec=_load_class(stack_cfg["action_codec"])(),
            data_bridge=_load_class(stack_cfg["data_bridge"])(),
            training_bridge=_load_class(stack_cfg["training_bridge"])(),
            checkpoint_codec=_load_class(stack_cfg["checkpoint_codec"])(),
        )
