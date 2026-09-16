"""The agent loop: run a policy against an MCP server and record a Trajectory.

A ``Trajectory`` is the unit of currency in reinforcement fine-tuning. It is the
complete history of one agent run - every state the policy saw, every action it
took, the log-probability it assigned to that action at sampling time, and
everything the environment returned. The judge scores trajectories; the optimiser
consumes them.

Recording the sampling-time log-probability is not optional bookkeeping. The
clipped surrogate objective in ``grpo.py`` needs the ratio between the current
policy's probability and the probability under the policy that actually did the
sampling, so the old value has to be captured at rollout time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .mcp_server import MCPServer
from .policy import ANSWER, ToolPolicy, fill_arguments, state_key
from .tasks import Task


@dataclass
class Step:
    """One decision plus its consequence."""

    state: str
    action: str
    old_log_prob: float
    arguments: Dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    observation: str = ""
    error: str = ""


@dataclass
class Trajectory:
    """One complete agent run."""

    task: Task
    steps: List[Step] = field(default_factory=list)
    finished: bool = False
    reward: float = 0.0
    advantage: float = 0.0

    @property
    def tool_calls(self) -> List[str]:
        return [step.action for step in self.steps if step.action != ANSWER]

    @property
    def failed_calls(self) -> int:
        return sum(1 for step in self.steps if not step.ok)

    @property
    def observations(self) -> List[str]:
        return [step.observation for step in self.steps if step.ok and step.observation]

    def transcript(self) -> str:
        """A plain-text rendering, which is what an LLM judge is shown."""

        lines = ["TASK ({}): {}".format(self.task.kind, self.task.prompt)]
        for i, step in enumerate(self.steps, start=1):
            if step.action == ANSWER:
                lines.append("{}. answer: {}".format(i, self.final_answer()))
                continue
            lines.append("{}. call {}({})".format(i, step.action, _render(step.arguments)))
            if step.ok:
                lines.append("   -> {}".format(_clip(step.observation)))
            else:
                lines.append("   -> ERROR {}".format(step.error))
        if not self.finished:
            lines.append("(the run hit the step limit without answering)")
        return "\n".join(lines)

    def final_answer(self) -> str:
        observations = self.observations
        return observations[-1] if observations else "(no evidence gathered)"


def _render(arguments: Dict[str, Any]) -> str:
    return ", ".join("{}={!r}".format(key, value) for key, value in sorted(arguments.items()))


def _clip(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def rollout(
    policy: ToolPolicy,
    server: MCPServer,
    task: Task,
    max_steps: int = 5,
    temperature: float = 1.0,
) -> Trajectory:
    """Run one episode and return its Trajectory."""

    trajectory = Trajectory(task=task)
    history: List[str] = []
    observations: List[str] = []

    for _ in range(max_steps):
        state = state_key(task.kind, history)
        action, old_log_prob = policy.sample(state, temperature)

        if action == ANSWER:
            trajectory.steps.append(Step(state=state, action=ANSWER, old_log_prob=old_log_prob))
            trajectory.finished = True
            break

        arguments = fill_arguments(action, task.prompt, observations)
        result = server.call_tool(action, arguments)
        trajectory.steps.append(
            Step(
                state=state,
                action=action,
                old_log_prob=old_log_prob,
                arguments=arguments,
                ok=result.ok,
                observation=result.content,
                error=result.error,
            )
        )
        history.append(action)
        if result.ok and result.content:
            observations.append(result.content)

    return trajectory


def rollout_group(
    policy: ToolPolicy,
    server: MCPServer,
    task: Task,
    group_size: int,
    max_steps: int = 5,
    temperature: float = 1.0,
) -> List[Trajectory]:
    """Sample ``group_size`` trajectories for one task.

    This is the "sample a group" step of GRPO. The group is what makes a separate
    value network unnecessary: the group's own mean reward is the baseline.
    """

    return [
        rollout(policy, server, task, max_steps=max_steps, temperature=temperature)
        for _ in range(group_size)
    ]


def greedy_rollout(
    policy: ToolPolicy, server: MCPServer, task: Task, max_steps: int = 5
) -> Trajectory:
    """Deterministic rollout, used for evaluation rather than training."""

    trajectory = Trajectory(task=task)
    history: List[str] = []
    observations: List[str] = []

    for _ in range(max_steps):
        state = state_key(task.kind, history)
        action = policy.greedy(state)
        log_prob = policy.log_prob(state, action)

        if action == ANSWER:
            trajectory.steps.append(Step(state=state, action=ANSWER, old_log_prob=log_prob))
            trajectory.finished = True
            break

        arguments = fill_arguments(action, task.prompt, observations)
        result = server.call_tool(action, arguments)
        trajectory.steps.append(
            Step(
                state=state,
                action=action,
                old_log_prob=log_prob,
                arguments=arguments,
                ok=result.ok,
                observation=result.content,
                error=result.error,
            )
        )
        history.append(action)
        if result.ok and result.content:
            observations.append(result.content)

    return trajectory


def describe(trajectories: List[Trajectory]) -> Dict[str, float]:
    """Summary statistics for a batch, for the training log."""

    if not trajectories:
        return {"mean_reward": 0.0, "finish_rate": 0.0, "mean_calls": 0.0, "error_rate": 0.0}
    total_calls = sum(len(t.tool_calls) for t in trajectories)
    total_errors = sum(t.failed_calls for t in trajectories)
    return {
        "mean_reward": sum(t.reward for t in trajectories) / len(trajectories),
        "finish_rate": sum(1.0 for t in trajectories if t.finished) / len(trajectories),
        "mean_calls": total_calls / len(trajectories),
        "error_rate": (total_errors / total_calls) if total_calls else 0.0,
    }
