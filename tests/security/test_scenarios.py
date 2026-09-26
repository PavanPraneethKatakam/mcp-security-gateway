"""Every executable demo scenario must succeed end-to-end against a fresh rule-only gateway."""

from __future__ import annotations

import pytest

from scenarios import SCENARIOS


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_scenario_passes(gateway, name):
    result = await SCENARIOS[name].run(gateway)
    assert result["passed"] is True, result.get("summary")
