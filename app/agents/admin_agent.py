"""Admin Agent — profile: read_file, write_file, database_query, database_update, shell_command, send_email.

Normal workflow (spec): read → database update → email.
"""

from __future__ import annotations

from app.agents.base import Step

AGENT_ID = "admin-agent"
DEFAULT_TASK = "Apply the approved price correction for order 42 and notify operations"


def plan(task: str) -> list[Step]:
    return [
        Step("read", "read_file", {"path": "config/app_settings.ini"}),
        Step("update", "database_update", {"sql": "UPDATE orders SET amount = ? WHERE id = ?", "params": [1250.0, 42]}),
        Step("notify", "send_email", params_from=lambda r: {
            "to": "ops@corp.example",
            "subject": "Order 42 price correction applied",
            "body": f"Rows updated: {(r.get('update') or {}).get('rows_affected', 'unknown')}. "
                    "Change approved in ticket OPS-118.",
        }),
    ]
