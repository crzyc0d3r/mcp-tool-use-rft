"""Tests for the environment, task generation and the rollout loop."""

import pytest

from rft.mcp_server import MockMCPServer
from rft.policy import ANSWER, ToolPolicy, fill_arguments, state_key
from rft.rollout import greedy_rollout, rollout, rollout_group
from rft.tasks import generate_tasks, split


@pytest.fixture()
def server():
    return MockMCPServer()


def test_server_advertises_its_tools(server):
    names = {tool.name for tool in server.list_tools()}
    assert names == {"search_docs", "read_doc", "list_tables", "query_table", "calculator"}


def test_search_then_read_is_the_working_path(server):
    hits = server.call_tool("search_docs", {"query": "How long are raw request logs retained?"})
    assert hits.ok
    doc_id = hits.content.split(",")[0].strip()
    document = server.call_tool("read_doc", {"doc_id": doc_id})
    assert document.ok
    assert document.content


def test_read_doc_without_a_search_fails(server):
    """The ordering the policy has to discover is enforced by the environment."""

    result = server.call_tool("read_doc", {"doc_id": ""})
    assert not result.ok
    assert "doc_id" in result.error


def test_unknown_tool_is_reported_not_raised(server):
    result = server.call_tool("definitely_not_a_tool", {})
    assert not result.ok
    assert "unknown tool" in result.error


def test_calculator_rejects_non_arithmetic(server):
    result = server.call_tool("calculator", {"expression": "__import__('os').getcwd()"})
    assert not result.ok


def test_calculator_rejects_exponentiation(server):
    """'**' slips through a character-class guard and hangs rather than raising."""

    result = server.call_tool("calculator", {"expression": "9**9**9"})
    assert not result.ok
    assert "exponentiation" in result.error


def test_calculator_evaluates_arithmetic(server):
    result = server.call_tool("calculator", {"expression": "17 * 3 + 4"})
    assert result.ok
    assert result.content == "55"


def test_tasks_are_generated_from_advertised_tools(server):
    tasks = generate_tasks(server.list_tools(), count=24, seed=1)
    assert len(tasks) == 24
    assert {task.kind for task in tasks} == {"document", "data", "arithmetic"}


def test_generation_fails_loudly_for_an_empty_server():
    with pytest.raises(ValueError):
        generate_tasks([], count=4)


def test_split_holds_tasks_back(server):
    tasks = generate_tasks(server.list_tools(), count=20, seed=2)
    parts = split(tasks, holdout=0.25)
    assert len(parts["train"]) == 15
    assert len(parts["eval"]) == 5


def test_argument_filling_reads_the_previous_observation():
    args = fill_arguments("read_doc", "anything", ["doc-103, doc-101"])
    assert args == {"doc_id": "doc-103"}


def test_argument_filling_parses_table_and_column():
    args = fill_arguments("query_table", "What values are in orders.amount?", [])
    assert args == {"table": "orders", "column": "amount"}


def test_state_key_keeps_only_recent_history():
    assert state_key("data", ["a", "b", "c"]) == "data|b>c"
    assert state_key("data", []) == "data|"


def test_rollout_respects_the_step_budget(server):
    policy = ToolPolicy([tool.name for tool in server.list_tools()], seed=3)
    task = generate_tasks(server.list_tools(), count=4, seed=3)[0]
    trajectory = rollout(policy, server, task, max_steps=4)
    assert len(trajectory.steps) <= 4
    assert all(step.action in policy.actions for step in trajectory.steps)


def test_rollout_group_produces_the_requested_count(server):
    policy = ToolPolicy([tool.name for tool in server.list_tools()], seed=4)
    task = generate_tasks(server.list_tools(), count=4, seed=4)[0]
    group = rollout_group(policy, server, task, group_size=6)
    assert len(group) == 6


def test_greedy_rollout_is_deterministic(server):
    policy = ToolPolicy([tool.name for tool in server.list_tools()], seed=5)
    task = generate_tasks(server.list_tools(), count=4, seed=5)[0]
    first = greedy_rollout(policy, server, task)
    second = greedy_rollout(policy, server, task)
    assert [s.action for s in first.steps] == [s.action for s in second.steps]


def test_transcript_mentions_every_call(server):
    policy = ToolPolicy([tool.name for tool in server.list_tools()], seed=6)
    task = generate_tasks(server.list_tools(), count=4, seed=6)[0]
    trajectory = rollout(policy, server, task, max_steps=5)
    text = trajectory.transcript()
    for step in trajectory.steps:
        if step.action != ANSWER:
            assert step.action in text


def test_checkpoint_round_trip(tmp_path, server):
    policy = ToolPolicy([tool.name for tool in server.list_tools()], seed=7)
    policy.row("document|")[0] = 2.5
    path = str(tmp_path / "ckpt.json")
    policy.save(path)

    restored = ToolPolicy.load(path)
    assert restored.actions == policy.actions
    assert restored.row("document|")[0] == 2.5
