"""Turn a server's advertised tools into a training set of tasks.

The point of this module is that nothing here is hand-written per server. You
point the trainer at an MCP server, it calls ``list_tools()``, and the generator
emits scenarios that exercise the tools that are actually present. A server
without a ``calculator`` tool simply never produces arithmetic tasks.

A ``Task`` carries a ``kind`` label. The policy is keyed partly on that label, so
the model can learn a different tool habit for each family of request - which is
the whole point of the exercise.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .mcp_server import ToolSpec

_DOC_QUESTIONS = [
    "How long are raw request logs retained?",
    "What has to accompany a production deploy?",
    "When does a Sev-1 incident page the on-call rotation?",
    "What must a new service expose when it starts?",
]

_DATA_QUESTIONS = [
    ("orders", "amount"),
    ("orders", "region"),
    ("signups", "count"),
    ("signups", "channel"),
]

_ARITHMETIC = [
    "17 * 3 + 4",
    "(120 + 340) / 2",
    "890 - 55 * 2",
    "12 + 19 + 4 + 31",
]


@dataclass(frozen=True)
class Task:
    """One scenario the agent is asked to complete."""

    kind: str
    prompt: str
    # Tools that a competent solution is expected to touch, in order. Used only
    # by the offline heuristic judge - the LLM judge never sees it, and the
    # policy never sees it either.
    reference_tools: Sequence[str] = field(default_factory=tuple)


def generate_tasks(tools: Sequence[ToolSpec], count: int = 24, seed: int = 0) -> List[Task]:
    """Build ``count`` tasks from whatever tools the server advertises."""

    available = {tool.name for tool in tools}
    rng = random.Random(seed)
    pools: List[Task] = []

    if {"search_docs", "read_doc"} <= available:
        for question in _DOC_QUESTIONS:
            pools.append(
                Task(
                    kind="document",
                    prompt=question,
                    reference_tools=("search_docs", "read_doc"),
                )
            )

    if {"list_tables", "query_table"} <= available:
        for table, column in _DATA_QUESTIONS:
            pools.append(
                Task(
                    kind="data",
                    prompt="What values are in {}.{}?".format(table, column),
                    reference_tools=("list_tables", "query_table"),
                )
            )

    if "calculator" in available:
        for expression in _ARITHMETIC:
            pools.append(
                Task(
                    kind="arithmetic",
                    prompt="Compute {}.".format(expression),
                    reference_tools=("calculator",),
                )
            )

    if not pools:
        raise ValueError(
            "no task family matches the advertised tools: {}".format(sorted(available))
        )

    tasks = [pools[i % len(pools)] for i in range(count)]
    rng.shuffle(tasks)
    return tasks


def split(tasks: Sequence[Task], holdout: float = 0.25) -> Dict[str, List[Task]]:
    """Split tasks into train/eval so improvement can be measured off-train."""

    cut = max(1, int(len(tasks) * (1.0 - holdout)))
    return {"train": list(tasks[:cut]), "eval": list(tasks[cut:])}
