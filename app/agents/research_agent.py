"""Research Agent — least-privilege profile: read_file, search_files, http_request.

Normal workflow (spec): search → read → HTTP lookup.
"""

from __future__ import annotations

import re

from app.agents.base import Step, first_match_path

AGENT_ID = "research-agent"
DEFAULT_TASK = "Research the Model Context Protocol"


def _topic(task: str) -> str:
    """Extract a search keyword from the task ("Research the Model Context Protocol" -> "Model Context Protocol")."""
    words = re.sub(r"^(research|find|look up|summari[sz]e)\s+(the\s+)?", "", task.strip(), flags=re.I)
    return words or "MCP"


def plan(task: str) -> list[Step]:
    topic = _topic(task)
    query = "MCP" if "context protocol" in topic.lower() else topic.split()[0]
    return [
        Step("search", "search_files", {"query": query}),
        Step("read", "read_file",
             params_from=lambda r: {"path": first_match_path(r, "search", "research/mcp_overview.md")}),
        Step("lookup", "http_request",
             {"url": f"https://en.wikipedia.org/wiki/{topic.replace(' ', '_')}", "method": "GET"}),
    ]
