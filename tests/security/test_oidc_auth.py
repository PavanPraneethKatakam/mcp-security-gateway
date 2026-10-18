from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.auth import Authenticator, hash_key
from app.api.oidc import OIDCVerifier
from app.config import Policy, get_settings
from app.main import app
from tests.oidc_mock import MockIdP

OPERATOR_KEY = "operator-key-0123456789abcdef"


@pytest.fixture
def idp() -> MockIdP:
    return MockIdP()


@pytest.fixture
def oidc_client(idp) -> Iterator[TestClient]:
    with TestClient(app) as client:
        client.post("/admin/reset")
        settings = get_settings().model_copy(update={
            "env": "production", "api_keys": f"o:operator:{hash_key(OPERATOR_KEY)}",
            "oidc_issuer": idp.issuer, "oidc_audience": idp.audience})
        original = app.state.auth
        auth = Authenticator(settings, policy=app.state.gateway.policy, audit=app.state.gateway.store.audit)
        auth.oidc = OIDCVerifier(idp.issuer, idp.audience, fetch_json=idp.fetch)
        app.state.auth = auth
        yield client
        app.state.auth = original


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_operator_group_can_read_and_is_attributed(oidc_client, idp):
    r = oidc_client.get("/approvals", headers=bearer(idp.mint()))
    assert r.status_code == 200


def test_viewer_group_cannot_approve(oidc_client, idp):
    tok = idp.mint(groups=["gateway-viewers"])
    assert oidc_client.get("/events", headers=bearer(tok)).status_code == 200
    assert oidc_client.post("/approvals/x/approve", headers=bearer(tok), json={}).status_code == 403


def test_no_mapped_group_is_forbidden(oidc_client, idp):
    assert oidc_client.get("/events", headers=bearer(idp.mint(groups=["staff"]))).status_code == 403


def test_highest_mapped_role_wins(oidc_client, idp):
    tok = idp.mint(groups=["gateway-viewers", "gateway-admins"])
    assert oidc_client.post("/admin/reset", headers=bearer(tok)).status_code == 200


def test_bad_tokens_are_401_never_api_keys(oidc_client, idp):
    other = MockIdP()
    assert oidc_client.get("/events", headers=bearer(other.mint(kid=idp.current,
                                                                key=other.keys[other.current]))).status_code == 401
    assert oidc_client.get("/events", headers=bearer(idp.mint(exp=1))).status_code == 401


def test_long_real_world_tokens_are_accepted(oidc_client, idp):
    tok = idp.mint(groups=["gateway-operators"] + [f"team-{i:04d}" for i in range(150)])
    assert len(tok) > 512
    assert oidc_client.get("/events", headers=bearer(tok)).status_code == 200


def test_api_keys_still_work_alongside_oidc(oidc_client):
    assert oidc_client.get("/events", headers=bearer(OPERATOR_KEY)).status_code == 200


def test_jwt_without_oidc_configured_is_401(idp):
    with TestClient(app) as client:
        settings = get_settings().model_copy(update={"env": "production",
                                                     "api_keys": f"o:operator:{hash_key(OPERATOR_KEY)}"})
        original = app.state.auth
        app.state.auth = Authenticator(settings, policy=app.state.gateway.policy)
        try:
            assert client.get("/events", headers=bearer(idp.mint())).status_code == 401
        finally:
            app.state.auth = original


def test_identity_policy_is_strict():
    from app.config import get_policy

    raw = get_policy().model_dump(mode="json")
    for t in raw["tools"].values():
        t.pop("name")
    for a in raw["agents"].values():
        a.pop("agent_id")
    raw["identity"] = {"oidc": {"role_map": {"g": "agent"}}}          # OIDC can never grant the agent role
    with pytest.raises(ValueError):
        Policy.from_mapping(raw)
    raw["identity"] = {"oidc": {"unknown_key": 1}}
    with pytest.raises(ValueError):
        Policy.from_mapping(raw)


@pytest.fixture
def sod_gateway(oidc_client, idp, sandbox):
    """The app's gateway with OIDC-enabled settings and a policy that holds the test webhook call."""
    from tests.integration.test_separation_of_duties import sod_policy

    g = app.state.gateway
    original = (g.policy, g.settings)
    g.settings = g.settings.model_copy(update={"oidc_issuer": idp.issuer, "oidc_audience": idp.audience})

    def use(two_person: tuple[str, ...]) -> None:
        g.policy = sod_policy(mode="oidc", two_person=two_person)

    yield use
    g.policy, g.settings = original


def _hold_as(client, token: str) -> str:
    from tests.security.test_approval_security import held_request

    call = held_request(request_id="api-held-1").model_dump(mode="json")
    r = client.post("/tool-call", headers=bearer(token), json=call)
    assert r.status_code == 200, r.text
    assert r.json()["decision"] == "HUMAN_APPROVAL_REQUIRED", r.json()["reasons"]
    return r.json()["approval_id"]


def test_api_separation_of_duties_one_person_tool(oidc_client, idp, sod_gateway):
    sod_gateway(())
    alice = idp.mint(sub="alice", email="alice@example.com")
    bob = idp.mint(sub="bob", email="bob@example.com")
    aid = _hold_as(oidc_client, alice)
    r = oidc_client.post(f"/approvals/{aid}/approve", headers=bearer(alice), json={})
    assert r.status_code == 403 and "submitter" in r.json()["detail"]
    r = oidc_client.post(f"/approvals/{aid}/approve", headers=bearer(OPERATOR_KEY), json={})
    assert r.status_code == 403 and "signed-in person" in r.json()["detail"]
    r = oidc_client.post(f"/approvals/{aid}/approve", headers=bearer(bob), json={})
    assert r.status_code == 200 and r.json()["status"] == "APPROVED", r.text
    assert [a["principal"] for a in r.json()["approvals"]] == ["bob@example.com"]


def test_api_two_person_tool_records_a_partial_approval(oidc_client, idp, sod_gateway):
    sod_gateway(("http_request",))
    aid = _hold_as(oidc_client, idp.mint(sub="alice", email="alice@example.com"))
    r = oidc_client.post(f"/approvals/{aid}/approve", headers=bearer(idp.mint(sub="bob", email="bob@example.com")),
                         json={})
    assert r.status_code == 200 and r.json()["status"] == "PENDING" and len(r.json()["approvals"]) == 1


def test_unverified_email_principal_is_named_by_subject(oidc_client, idp):
    r = oidc_client.get("/health", headers=bearer(idp.mint(sub="s-42", email="bob@example.com", email_verified=False)))
    assert r.status_code == 200 and r.json()["principal"]["name"] == "s-42"
