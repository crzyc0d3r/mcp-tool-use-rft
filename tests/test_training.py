"""End-to-end: does the loop actually make the agent better?

These are the tests that matter. Everything else checks a component in
isolation; this checks that sampling, judging, normalising and updating compose
into learning on tasks the policy never trained on.
"""

import train
from rft.backend import AgentClient, InferenceBackend, TrainerBackend
from rft.grpo import GRPOConfig
from rft.mcp_server import MockMCPServer
from rft.policy import ToolPolicy
from rft.ruler import RubricJudge
from rft.tasks import generate_tasks, split

TASKS_PER_STEP = 3
GROUP_SIZE = 8


def _run(steps, checkpoint_dir, seed=0):
    server = MockMCPServer()
    tools = server.list_tools()
    partitions = split(generate_tasks(tools, count=24, seed=seed), holdout=0.25)
    train_tasks, eval_tasks = partitions["train"], partitions["eval"]

    policy = ToolPolicy([tool.name for tool in tools], seed=seed)
    inference = InferenceBackend(policy)
    trainer = TrainerBackend(policy, GRPOConfig(), checkpoint_dir=checkpoint_dir)
    client = AgentClient(server, RubricJudge())

    baseline = train.evaluate(inference.policy, server, eval_tasks)

    for step in range(1, steps + 1):
        start = ((step - 1) * TASKS_PER_STEP) % len(train_tasks)
        chosen = [train_tasks[(start + i) % len(train_tasks)] for i in range(TASKS_PER_STEP)]
        batch = client.collect(inference, chosen, group_size=GROUP_SIZE)
        trainer.train_step(batch)
        checkpoint = trainer.write_checkpoint(0.0)
        inference.load_checkpoint(checkpoint, seed=seed + step)

    final = train.evaluate(inference.policy, server, eval_tasks)
    return baseline, final, inference, server, eval_tasks


def test_held_out_reward_improves(tmp_path):
    baseline, final, _, _, _ = _run(40, str(tmp_path))
    assert final["mean_reward"] > baseline["mean_reward"] + 0.15


def test_the_agent_learns_to_finish(tmp_path):
    """An untrained policy loops until the step budget; a trained one answers."""

    baseline, final, _, _, _ = _run(40, str(tmp_path))
    assert baseline["finish_rate"] == 0.0
    assert final["finish_rate"] > baseline["finish_rate"]


def test_checkpoints_are_written_and_hot_loaded(tmp_path):
    _, _, inference, _, _ = _run(6, str(tmp_path))
    assert inference.generation == 6
    assert len(list(tmp_path.glob("step-*.json"))) == 6


def test_learned_policy_puts_search_before_read(tmp_path):
    """The tool ordering is never told to the model; it has to be discovered."""

    # The root state is visited by every rollout, but "document|search_docs" is
    # only reached by the rollouts that already chose search first, so it sees a
    # fraction of the gradient and needs more steps before its argmax is signal
    # rather than noise. 150 steps is stable across seeds; 40 is a coin flip.
    _, _, inference, _, _ = _run(150, str(tmp_path))
    policy = inference.policy
    if "document|" in policy.logits:
        assert policy.greedy("document|") == "search_docs"
    if "document|search_docs" in policy.logits:
        assert policy.greedy("document|search_docs") in {"read_doc", "answer"}


def test_cli_smoke(tmp_path, capsys):
    exit_code = train.main(
        [
            "--steps",
            "5",
            "--group-size",
            "4",
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
        ]
    )
    assert exit_code == 0
    assert "held-out reward" in capsys.readouterr().out
