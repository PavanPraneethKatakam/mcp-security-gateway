"""Data Agent — least-privilege profile: read_file, search_files, database_query, export_data.

Normal workflow (spec): read → database query → aggregate → export.
"""

from __future__ import annotations

from typing import Any

from app.agents.base import Step

AGENT_ID = "data-agent"
DEFAULT_TASK = "Build the quarterly revenue-by-product summary"


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    """Local (tool-free) aggregation of the query rows: totals and the top product."""
    rows = (results.get("query") or {}).get("rows") or []
    totals = {str(product): float(total) for product, total in rows}
    top = max(totals, key=totals.get) if totals else None
    return {"products": len(totals), "grand_total": round(sum(totals.values()), 2), "top_product": top}


def plan(task: str) -> list[Step]:
    return [
        Step("read", "read_file", {"path": "reports/q3_sales.csv"}),
        Step("query", "database_query",
             {"sql": "SELECT product, ROUND(SUM(amount), 2) FROM orders GROUP BY product ORDER BY 2 DESC"}),
        Step("aggregate", local=aggregate),
        Step("export", "export_data", {"table": "orders", "columns": ["id", "product", "amount", "created_at"]}),
    ]
