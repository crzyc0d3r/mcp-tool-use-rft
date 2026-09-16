"""Train an agent policy to use an MCP server's tools, by reinforcement.

Run it with no arguments and it trains against the bundled mock server:

    python train.py

The loop it runs is the standard one:

    1. the client asks the inference backend for completions
    2. the backend samples a group of trajectories
    3. the agent takes those actions against the MCP server
    4. the judge scores the group, relatively
    5. the trainer applies a GRPO update
    6. the new checkpoint is hot-loaded into the inference backend
    7. repeat

Watch the ``eval`` column: it is greedy (temperature 0) performance on tasks the
policy never trained on, which is the only number that means anything.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Sequence

from rft.backend import AgentClient, InferenceBackend, TrainerBackend
from rft.grpo import GRPOConfig
from rft.mcp_server import MockMCPServer
from rft.policy import ToolPolicy
from rft.rollout import Trajectory, describe, greedy_rollout
from rft.ruler import LLMJudge, RubricJudge, assign_rewards
from rft.tasks import Task, generate_tasks, split


_EVAL_JUDGE = RubricJudge()


def evaluate(policy: ToolPolicy, server, tasks: Sequence[Task]) -> dict:
    """Greedy rollouts on held-out tasks, scored with a fixed offline rubric.

    Evaluation deliberately does *not* use the training judge. If the same judge
    both supplies the reward and reports the score, the number goes up whenever
    the policy learns to please the judge, which is the failure this metric is
    supposed to catch.
    """

    trajectories: List[Trajectory] = [greedy_rollout(policy, server, task) for task in tasks]
    assign_rewards(_EVAL_JUDGE, trajectories)
    return describe(trajectories)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50, help="training iterations")
    parser.add_argument("--group-size", type=int, default=8, help="completions per task")
    parser.add_argument("--tasks-per-step", type=int, default=3, help="tasks sampled per step")
    parser.add_argument("--max-steps", type=int, default=5, help="tool calls per episode")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--learning-rate", type=float, default=0.35)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--inner-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument(
        "--judge",
        choices=("rubric", "llm"),
        default="rubric",
        help="'llm' needs RFT_JUDGE_API_KEY and falls back to 'rubric' if absent",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)

    server = MockMCPServer()
    tools = server.list_tools()
    tool_names = [tool.name for tool in tools]

    tasks = generate_tasks(tools, count=24, seed=args.seed)
    partitions = split(tasks, holdout=0.25)
    train_tasks, eval_tasks = partitions["train"], partitions["eval"]

    judge = LLMJudge() if args.judge == "llm" else RubricJudge()
    if args.judge == "llm" and not judge.available():
        print("RFT_JUDGE_API_KEY is not set; falling back to the offline rubric judge.")

    policy = ToolPolicy(tool_names, seed=args.seed)
    inference = InferenceBackend(policy)
    trainer = TrainerBackend(
        policy,
        GRPOConfig(
            learning_rate=args.learning_rate,
            clip_epsilon=args.clip_epsilon,
            kl_beta=args.kl_beta,
            inner_epochs=args.inner_epochs,
        ),
        checkpoint_dir=args.checkpoint_dir,
    )
    client = AgentClient(server, judge)

    print("tools advertised : {}".format(", ".join(tool_names)))
    print("tasks            : {} train / {} eval".format(len(train_tasks), len(eval_tasks)))
    print("judge            : {}".format(type(judge).__name__))
    print()
    header = "{:>5}  {:>8}  {:>8}  {:>7}  {:>7}  {:>8}  {:>6}".format(
        "step", "reward", "eval", "calls", "errors", "kl", "clip"
    )
    print(header)
    print("-" * len(header))

    baseline = evaluate(inference.policy, server, eval_tasks)
    print(
        "{:>5}  {:>8}  {:>8.3f}  {:>7.2f}  {:>7.2f}  {:>8}  {:>6}".format(
            0, "-", baseline["mean_reward"], baseline["mean_calls"], baseline["error_rate"], "-", "-"
        )
    )

    for step in range(1, args.steps + 1):
        # Cycle deterministically through the training tasks.
        start = ((step - 1) * args.tasks_per_step) % len(train_tasks)
        chosen = [train_tasks[(start + i) % len(train_tasks)] for i in range(args.tasks_per_step)]

        batch = client.collect(
            inference,
            chosen,
            group_size=args.group_size,
            max_steps=args.max_steps,
            temperature=args.temperature,
        )
        stats = trainer.train_step(batch)

        checkpoint = trainer.write_checkpoint(describe(batch)["mean_reward"])
        inference.load_checkpoint(checkpoint, seed=args.seed + step)

        if step % 5 == 0 or step == args.steps:
            train_stats = describe(batch)
            eval_stats = evaluate(inference.policy, server, eval_tasks)
            print(
                "{:>5}  {:>8.3f}  {:>8.3f}  {:>7.2f}  {:>7.2f}  {:>8.4f}  {:>6.2f}".format(
                    step,
                    train_stats["mean_reward"],
                    eval_stats["mean_reward"],
                    eval_stats["mean_calls"],
                    eval_stats["error_rate"],
                    stats.kl,
                    stats.clipped_fraction,
                )
            )

    print()
    print("learned tool ordering (greedy action per state):")
    for state in sorted(inference.policy.logits):
        print("  {:<28} -> {}".format(state, inference.policy.greedy(state)))

    final = evaluate(inference.policy, server, eval_tasks)
    print()
    print(
        "held-out reward {:.3f} -> {:.3f}  (tool calls {:.2f} -> {:.2f})".format(
            baseline["mean_reward"],
            final["mean_reward"],
            baseline["mean_calls"],
            final["mean_calls"],
        )
    )
    print("checkpoints in {}".format(os.path.abspath(args.checkpoint_dir)))
    if isinstance(judge, LLMJudge) and judge.fallback_count:
        print("note: the LLM judge fell back to the rubric {} times".format(judge.fallback_count))
    return 0


if __name__ == "__main__":
    sys.exit(main())
