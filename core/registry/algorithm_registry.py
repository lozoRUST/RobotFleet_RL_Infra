from __future__ import annotations
import importlib

def _load_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

class AlgorithmRegistry:
    @staticmethod
    def create(cfg: dict):
        plugin_cls = _load_class(cfg["plugin"])
        return plugin_cls(cfg.get("config", {}))
