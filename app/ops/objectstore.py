"""Create-only object stores for off-box audit copies, anchors and backups.

``put`` never overwrites: an existing name raises ``ObjectExists``. Azure Blob Storage is used over its REST API
with a SAS-bearing container URL (no SDK dependency); the SAS query string never appears in exceptions or logs.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Protocol
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

API_VERSION = "2023-11-03"


class ObjectExists(Exception):
    """The object name is already taken (stores are create-only)."""


class StoreError(Exception):
    """The store could not be reached or refused the request. Never carries credentials."""


class ObjectStore(Protocol):
    def put(self, name: str, data: bytes) -> None: ...
    def get(self, name: str) -> bytes: ...
    def list(self, prefix: str) -> list[str]: ...


def _check_name(name: str) -> str:
    parts = PurePosixPath(name).parts
    if not name or name.startswith("/") or ".." in parts or "\\" in name or "\x00" in name:
        raise ValueError(f"invalid object name {name!r}")
    return name


class LocalObjectStore:
    """A directory acting as a create-only object store (tests and local runs)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.root / _check_name(name)

    def put(self, name: str, data: bytes) -> None:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError as exc:
            raise ObjectExists(name) from exc
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(path, 0o444)

    def get(self, name: str) -> bytes:
        try:
            return self._path(name).read_bytes()
        except FileNotFoundError as exc:
            raise KeyError(name) from exc

    def list(self, prefix: str) -> list[str]:
        names = [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]
        return sorted(n for n in names if n.startswith(prefix))


class AzureBlobStore:
    """One Azure Blob container addressed by a SAS URL (``https://acct.blob.core.windows.net/container?sv=...``)."""

    def __init__(self, container_url: str, client: httpx.Client | None = None) -> None:
        parts = urlsplit(container_url)
        if parts.scheme != "https" or not parts.netloc or not parts.path.strip("/"):
            raise ValueError("container URL must be https://<account>.blob.core.windows.net/<container>?<sas>")
        self._base = urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))
        self._sas = parts.query
        self._client = client or httpx.Client(timeout=30.0)

    def _url(self, name: str = "", extra: str = "") -> str:
        path = f"{self._base}/{quote(_check_name(name))}" if name else self._base
        query = "&".join(q for q in (self._sas, extra) if q)
        return f"{path}?{query}" if query else path

    def _request(self, method: str, url: str, what: str, **kw: object) -> httpx.Response:
        try:
            return self._client.request(method, url, headers={"x-ms-version": API_VERSION,
                                                              **kw.pop("headers", {})}, **kw)  # type: ignore[arg-type]
        except httpx.HTTPError as exc:
            # The exception text may contain the URL (and so the SAS): report only the kind of failure.
            raise StoreError(f"{what}: {type(exc).__name__}") from None

    def put(self, name: str, data: bytes) -> None:
        r = self._request("PUT", self._url(name), f"put {name}", content=data,
                          headers={"x-ms-blob-type": "BlockBlob", "If-None-Match": "*"})
        if r.status_code in (409, 412):
            raise ObjectExists(name)
        if r.status_code not in (200, 201):
            raise StoreError(f"put {name}: HTTP {r.status_code}")

    def get(self, name: str) -> bytes:
        r = self._request("GET", self._url(name), f"get {name}")
        if r.status_code == 404:
            raise KeyError(name)
        if r.status_code != 200:
            raise StoreError(f"get {name}: HTTP {r.status_code}")
        return r.content

    def list(self, prefix: str) -> list[str]:
        names: list[str] = []
        marker = ""
        while True:
            extra = f"restype=container&comp=list&prefix={quote(prefix, safe='')}"
            if marker:
                extra += f"&marker={quote(marker, safe='')}"
            r = self._request("GET", self._url(extra=extra), f"list {prefix}")
            if r.status_code != 200:
                raise StoreError(f"list {prefix}: HTTP {r.status_code}")
            try:
                root = ET.fromstring(r.content)
            except ET.ParseError:
                raise StoreError(f"list {prefix}: unreadable response") from None
            names += [n.text for n in root.iter("Name") if n.text]
            marker = (root.findtext("NextMarker") or "").strip()
            if not marker:
                return sorted(names)


def open_store(url: str) -> ObjectStore:
    """``file:///abs/path`` → local directory store; ``https://...`` → Azure Blob container with SAS."""
    if url.startswith("file://"):
        path = urlsplit(url).path
        if not path.startswith("/"):
            raise ValueError("file:// store URLs must be absolute")
        return LocalObjectStore(Path(path))
    if url.startswith("https://"):
        return AzureBlobStore(url)
    raise ValueError("store URL must be file:///path or https://<account>.blob.core.windows.net/<container>?<sas>")
