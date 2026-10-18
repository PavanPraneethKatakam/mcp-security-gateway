from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.ops.objectstore import (
    AzureBlobStore,
    LocalObjectStore,
    ObjectExists,
    StoreError,
    open_store,
)

AZURE_URL = "https://acct.blob.core.windows.net/audit?sv=2023&sig=SECRET"


def test_local_put_is_create_only(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path)

    store.put("audit/a.txt", b"first")

    with pytest.raises(ObjectExists):
        store.put("audit/a.txt", b"second")

    assert store.get("audit/a.txt") == b"first"


def test_local_list_sorted_by_prefix(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path)
    store.put("audit/b/2", b"2")
    store.put("audit/a/1", b"1")
    store.put("anchors/x", b"x")

    assert store.list("audit/") == ["audit/a/1", "audit/b/2"]


@pytest.mark.parametrize(
    "name",
    [
        "..",
        "../x",
        "audit/../x",
        "/abs",
        "/etc/passwd",
    ],
)
def test_local_rejects_path_traversal(tmp_path: Path, name: str) -> None:
    store = LocalObjectStore(tmp_path)

    with pytest.raises(ValueError):
        store.put(name, b"data")

    with pytest.raises(ValueError):
        store.get(name)


def test_azure_put_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)
        store.put("audit/e1/x.jsonl", b'{"x":1}')

    assert len(requests) == 1
    request = requests[0]

    assert request.method == "PUT"
    assert request.url.scheme == "https"
    assert request.url.host == "acct.blob.core.windows.net"
    assert request.url.path == "/audit/audit/e1/x.jsonl"
    assert request.url.params.get("sv") == "2023"
    assert request.url.params.get("sig") == "SECRET"
    assert "sig=SECRET" in str(request.url)

    assert request.headers["x-ms-blob-type"] == "BlockBlob"
    assert request.headers["if-none-match"] == "*"
    assert request.headers["x-ms-version"] == "2023-11-03"
    assert request.content == b'{"x":1}'


def test_azure_put_conflict_is_object_exists() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)

        with pytest.raises(ObjectExists):
            store.put("audit/e1/x.jsonl", b"data")


def test_azure_error_hides_sas() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)

        with pytest.raises(StoreError) as exc_info:
            store.put("audit/e1/x.jsonl", b"data")

    message = str(exc_info.value)
    assert "SECRET" not in message
    assert "sig=" not in message


def test_azure_transport_error_hides_sas() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError(
            "boom https://acct.blob.core.windows.net/audit?sv=2023&sig=SECRET",
            request=request,
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)

        with pytest.raises(StoreError) as exc_info:
            store.put("audit/e1/x.jsonl", b"data")

    assert len(requests) == 1
    message = str(exc_info.value)
    assert "SECRET" not in message


def test_azure_get_and_missing() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/missing"):
            return httpx.Response(404, request=request)
        return httpx.Response(200, content=b"payload", request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)

        assert store.get("audit/e1/x") == b"payload"

        with pytest.raises(KeyError):
            store.get("audit/missing")

    assert [request.method for request in requests] == ["GET", "GET"]
    assert requests[0].url.path == "/audit/audit/e1/x"
    assert "sig=SECRET" in str(requests[0].url)


def test_azure_list_follows_pages() -> None:
    requests: list[httpx.Request] = []

    first_page = """\
<?xml version="1.0" encoding="utf-8"?>
<EnumerationResults>
  <Blobs>
    <Blob><Name>audit/z</Name></Blob>
    <Blob><Name>audit/a</Name></Blob>
  </Blobs>
  <NextMarker>m2</NextMarker>
</EnumerationResults>
"""

    second_page = """\
<?xml version="1.0" encoding="utf-8"?>
<EnumerationResults>
  <Blobs>
    <Blob><Name>audit/m</Name></Blob>
  </Blobs>
  <NextMarker></NextMarker>
</EnumerationResults>
"""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(200, text=first_page, request=request)
        return httpx.Response(200, text=second_page, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        store = AzureBlobStore(AZURE_URL, client=client)
        names = store.list("audit/")

    assert names == ["audit/a", "audit/m", "audit/z"]
    assert len(requests) == 2

    first_params = requests[0].url.params
    assert first_params.get("restype") == "container"
    assert first_params.get("comp") == "list"
    assert first_params.get("prefix") == "audit/"
    assert first_params.get("marker") is None

    second_params = requests[1].url.params
    assert second_params.get("marker") == "m2"


def test_open_store_dispatch(tmp_path: Path) -> None:
    local = open_store(f"file://{tmp_path}")
    assert isinstance(local, LocalObjectStore)

    azure = open_store(AZURE_URL)
    assert isinstance(azure, AzureBlobStore)

    with pytest.raises(ValueError):
        open_store("ftp://x")