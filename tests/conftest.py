"""Shared fixtures. Tests run against a throw-away sandbox so the real one is never modified."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["GATEWAY_DATA_DIR"] = tempfile.mkdtemp(prefix="gateway-test-")
os.environ["GATEWAY_LOG_LEVEL"] = "ERROR"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from app.config import get_policy, get_settings  # noqa: E402
from app.gateway.factory import build_gateway  # noqa: E402
from app.gateway.gateway import SecurityGateway  # noqa: E402
from app.mcp.schemas import ToolCallContext, ToolCallRequest  # noqa: E402
from app.mcp.tools import get_sandbox, reset_sandbox  # noqa: E402
from app.security.base import SessionState  # noqa: E402

SETTINGS = get_settings()
# The weights decide: config/tokenizer files are committed, the weights are not (fresh clones, CI).
INJECTION_MODEL_PRESENT = any((SETTINGS.injection_model_path / f).exists()
                              for f in ("model.safetensors", "pytorch_model.bin"))
ANOMALY_MODEL_PRESENT = SETTINGS.anomaly_model_file.exists()


@pytest.fixture
def policy():
    return get_policy()


@pytest.fixture
def sandbox():
    return reset_sandbox()


@pytest.fixture
def gateway(tmp_path, sandbox) -> SecurityGateway:
    """Rule-only gateway: deterministic and fast."""
    return build_gateway(events_db=tmp_path / "events.db", detection_mode="rules")


@pytest.fixture
def ml_gateway(tmp_path, sandbox) -> SecurityGateway:
    """ML-enhanced gateway (falls back to rules for any model that is not trained)."""
    return build_gateway(events_db=tmp_path / "events.db", detection_mode="ml")


def make_request(tool: str, parameters: dict | None = None, agent_id: str | None = "research-agent",
                 **context) -> ToolCallRequest:
    return ToolCallRequest(agent_id=agent_id, tool=tool, parameters=parameters or {},
                           context=ToolCallContext(**context))


async def analyze(gateway: SecurityGateway, req: ToolCallRequest, session: SessionState | None = None):
    """Run the six analyzers exactly as the gateway does; returns (scores, explanation)."""
    _, scores, explanation = await gateway._analyze(req, session or SessionState())
    return scores, explanation


__all__ = ["make_request", "analyze", "get_sandbox", "INJECTION_MODEL_PRESENT", "ANOMALY_MODEL_PRESENT"]
