from __future__ import annotations
import hashlib, os

class LocalObjectStore:
    """File-system backed object store for dev/test."""
    def __init__(self, root_uri: str):
        self.root = root_uri
        os.makedirs(root_uri, exist_ok=True)

    def put(self, key: str, data: bytes) -> str:
        path = os.path.join(self.root, key.lstrip("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def get(self, key: str) -> bytes:
        path = os.path.join(self.root, key.lstrip("/"))
        with open(path, "rb") as f:
            return f.read()

    def exists(self, key: str) -> bool:
        return os.path.exists(os.path.join(self.root, key.lstrip("/")))

    def checksum(self, key: str) -> str:
        data = self.get(key)
        return hashlib.sha256(data).hexdigest()
