"""Every executable demo scenario must succeed end-to-end against a fresh rule-only gateway."""

from __future__ import annotations

import pytest

from scenarios import SCENARIOS
from tests.conftest import INJECTION_MODEL_PRESENT


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_scenario_passes(gateway, name):
    result = await SCENARIOS[name].run(gateway)
    assert result["passed"] is True, result.get("summary")


@pytest.mark.slow
@pytest.mark.skipif(not INJECTION_MODEL_PRESENT, reason="trained DistilBERT classifier not present")
@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_scenario_passes_in_ml_mode(ml_gateway, name):
    """The ML-enhanced gateway must also behave as expected (regression guard for detector changes)."""
    result = await SCENARIOS[name].run(ml_gateway)
    assert result["passed"] is True, result.get("summary")
