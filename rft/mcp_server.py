"""The environment: an MCP server that advertises tools and executes calls.

Reinforcement fine-tuning needs an environment that can be stepped thousands of
times per training run. A hosted MCP server is a poor fit for that inner loop -
it is slow, rate limited, and usually non-deterministic. So this module defines a
small interface (``MCPServer``) with two implementations:

``MockMCPServer``
    A deterministic, in-process server over a toy document store and a toy
    tabular store. Fast enough to run a full GRPO training loop on a laptop CPU,
    and deterministic enough that reward differences come from the policy rather
    than from the environment.

``RemoteMCPServer``
    A thin adapter sketch for a real MCP endpoint. Kept deliberately small: the
    only thing the rest of the codebase needs from a server is ``list_tools()``
    and ``call_tool(name, arguments)``.

Everything downstream (task generation, rollouts, judging, training) is written
against the interface, so swapping the mock for a real server changes one line in
``train.py`` and nothing else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol


@dataclass(frozen=True)
class ToolSpec:
    """One tool as advertised by an MCP server's ``tools/list``."""

    name: str
    description: str
    # Argument name -> short description. A real MCP server returns a JSON
    # Schema here; we keep the flat form because the task generator only needs
    # argument names.
    arguments: Dict[str, str] = field(default_factory=dict)


@dataclass
class ToolResult:
    """The outcome of one ``tools/call``."""

    ok: bool
    content: str
    error: str = ""


class MCPServer(Protocol):
    """The only surface the trainer needs from an MCP server."""

    def list_tools(self) -> List[ToolSpec]:
        ...

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        ...


# --------------------------------------------------------------------------- #
# Mock server
# --------------------------------------------------------------------------- #

_DOCUMENTS = {
    "doc-101": (
        "Onboarding runbook. New services must register a health endpoint at "
        "/healthz and emit a readiness probe within 30 seconds of start."
    ),
    "doc-102": (
        "Incident policy. Sev-1 incidents page the on-call rotation immediately; "
        "Sev-3 incidents are triaged during business hours only."
    ),
    "doc-103": (
        "Retention policy. Raw request logs are kept for 30 days, aggregated "
        "metrics for 400 days, and audit records for 7 years."
    ),
    "doc-104": (
        "Deployment policy. Every production deploy requires a rollback plan and "
        "a named approver from the owning team."
    ),
}

_TABLES = {
    "orders": {
        "amount": [120, 340, 55, 890, 210],
        "region": ["emea", "amer", "emea", "apac", "amer"],
    },
    "signups": {
        "count": [12, 19, 4, 31],
        "channel": ["organic", "referral", "paid", "organic"],
    },
}

_SAFE_EXPRESSION = re.compile(r"^[0-9+\-*/(). ]+$")


class MockMCPServer:
    """A deterministic in-process stand-in for a real MCP server.

    Tools are intentionally *composable*: answering a document question needs
    ``search_docs`` before ``read_doc``, and answering a data question needs
    ``list_tables`` before ``query_table``. That ordering is what the policy has
    to discover; it is never given to the model.
    """

    def __init__(self) -> None:
        self.call_count = 0

    # -- discovery ---------------------------------------------------------- #

    def list_tools(self) -> List[ToolSpec]:
        return [
            ToolSpec(
                name="search_docs",
                description="Find document ids whose text matches a query.",
                arguments={"query": "free-text search terms"},
            ),
            ToolSpec(
                name="read_doc",
                description="Return the full text of one document id.",
                arguments={"doc_id": "a document id such as doc-101"},
            ),
            ToolSpec(
                name="list_tables",
                description="List the tables available in the data store.",
                arguments={},
            ),
            ToolSpec(
                name="query_table",
                description="Return one column of one table.",
                arguments={"table": "table name", "column": "column name"},
            ),
            ToolSpec(
                name="calculator",
                description="Evaluate an arithmetic expression.",
                arguments={"expression": "for example '3 * (4 + 5)'"},
            ),
        ]

    # -- execution ---------------------------------------------------------- #

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        self.call_count += 1
        handler = getattr(self, "_tool_" + name, None)
        if handler is None:
            return ToolResult(False, "", "unknown tool: {}".format(name))
        try:
            return handler(arguments or {})
        except Exception as exc:  # a tool error is an environment signal, not a crash
            return ToolResult(False, "", "{}: {}".format(type(exc).__name__, exc))

    def _tool_search_docs(self, args: Dict[str, Any]) -> ToolResult:
        query = str(args.get("query", "")).lower()
        if not query:
            return ToolResult(False, "", "missing required argument: query")
        terms = [t for t in re.split(r"\W+", query) if len(t) > 3]
        hits = []
        for doc_id, text in sorted(_DOCUMENTS.items()):
            lowered = text.lower()
            score = sum(1 for t in terms if t in lowered)
            if score:
                hits.append((score, doc_id))
        if not hits:
            return ToolResult(True, "no matching documents")
        hits.sort(key=lambda pair: (-pair[0], pair[1]))
        return ToolResult(True, ", ".join(doc_id for _, doc_id in hits[:3]))

    def _tool_read_doc(self, args: Dict[str, Any]) -> ToolResult:
        doc_id = str(args.get("doc_id", ""))
        if not doc_id:
            return ToolResult(False, "", "missing required argument: doc_id")
        if doc_id not in _DOCUMENTS:
            return ToolResult(False, "", "no such document: {}".format(doc_id))
        return ToolResult(True, _DOCUMENTS[doc_id])

    def _tool_list_tables(self, args: Dict[str, Any]) -> ToolResult:
        return ToolResult(True, ", ".join(sorted(_TABLES)))

    def _tool_query_table(self, args: Dict[str, Any]) -> ToolResult:
        table = str(args.get("table", ""))
        column = str(args.get("column", ""))
        if not table or not column:
            return ToolResult(False, "", "query_table needs both table and column")
        if table not in _TABLES:
            return ToolResult(False, "", "no such table: {}".format(table))
        if column not in _TABLES[table]:
            return ToolResult(False, "", "no such column: {}.{}".format(table, column))
        values = _TABLES[table][column]
        return ToolResult(True, ", ".join(str(v) for v in values))

    def _tool_calculator(self, args: Dict[str, Any]) -> ToolResult:
        expression = str(args.get("expression", ""))
        if not expression:
            return ToolResult(False, "", "missing required argument: expression")
        if not _SAFE_EXPRESSION.match(expression):
            return ToolResult(False, "", "expression contains unsupported characters")
        if "**" in expression:
            # The character class permits '*', so it also permits '**'. Left in,
            # a request like 9**9**9 does not raise - it hangs the process while
            # it allocates an enormous integer, which no try/except would catch.
            return ToolResult(False, "", "exponentiation is not supported")
        # With '**' excluded, the regex restricts the input to digits, whitespace,
        # brackets and the four arithmetic operators before it reaches eval.
        value = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
        return ToolResult(True, str(value))


# --------------------------------------------------------------------------- #
# Remote server adapter
# --------------------------------------------------------------------------- #


class RemoteMCPServer:
    """Adapter for a real MCP endpoint.

    Deliberately dependency-light: you inject any object that can perform
    ``tools/list`` and ``tools/call``, for example a session from the ``mcp``
    Python SDK wrapped in a small synchronous shim. Training against a live
    server is much slower than the mock, so treat this as the evaluation path
    rather than the inner training loop.
    """

    def __init__(self, session: Any) -> None:
        self._session = session

    def list_tools(self) -> List[ToolSpec]:
        specs: List[ToolSpec] = []
        for tool in self._session.list_tools():
            schema = getattr(tool, "inputSchema", None) or {}
            properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
            specs.append(
                ToolSpec(
                    name=tool.name,
                    description=getattr(tool, "description", "") or "",
                    arguments={
                        key: (value or {}).get("description", "")
                        for key, value in properties.items()
                    },
                )
            )
        return specs

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        try:
            result = self._session.call_tool(name, arguments)
        except Exception as exc:
            return ToolResult(False, "", "{}: {}".format(type(exc).__name__, exc))
        if getattr(result, "isError", False):
            return ToolResult(False, "", str(result))
        return ToolResult(True, str(getattr(result, "content", result)))
