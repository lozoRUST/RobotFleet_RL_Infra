from __future__ import annotations
import hashlib, os
from typing import Optional
from urllib.parse import urlparse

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


class S3ObjectStore:
    """S3-backed object store. Compatible with AWS S3 and MinIO."""

    def __init__(
        self,
        root_uri: str,
        endpoint_url: Optional[str] = None,
        region_name: Optional[str] = None,
    ):
        parsed = urlparse(root_uri)
        if parsed.scheme != "s3":
            raise ValueError(f"Expected s3:// URI, got {root_uri!r}")
        self.bucket = parsed.netloc
        # Strip leading slash from prefix; ensure no trailing slash
        self.prefix = parsed.path.strip("/")
        self.root_uri = root_uri.rstrip("/")

        import boto3

        kwargs: dict = {}
        if endpoint_url is not None:
            kwargs["endpoint_url"] = endpoint_url
        if region_name is not None:
            kwargs["region_name"] = region_name
        self._client = boto3.client("s3", **kwargs)

    def _full_key(self, key: str) -> str:
        key = key.lstrip("/")
        if self.prefix:
            return f"{self.prefix}/{key}"
        return key

    def put(self, key: str, data: bytes) -> str:
        full_key = self._full_key(key)
        self._client.put_object(Bucket=self.bucket, Key=full_key, Body=data)
        return f"s3://{self.bucket}/{full_key}"

    def get(self, key: str) -> bytes:
        full_key = self._full_key(key)
        resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
        return resp["Body"].read()

    def exists(self, key: str) -> bool:
        full_key = self._full_key(key)
        try:
            self._client.head_object(Bucket=self.bucket, Key=full_key)
            return True
        except self._client.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "404":
                return False
            raise

    def checksum(self, key: str) -> str:
        data = self.get(key)
        return hashlib.sha256(data).hexdigest()


def create_object_store(
    uri: str,
    endpoint_url: Optional[str] = None,
    region_name: Optional[str] = None,
) -> LocalObjectStore | S3ObjectStore:
    """Factory: pick the right object store based on URI scheme."""
    if uri.startswith("s3://"):
        return S3ObjectStore(uri, endpoint_url=endpoint_url, region_name=region_name)
    return LocalObjectStore(uri)
