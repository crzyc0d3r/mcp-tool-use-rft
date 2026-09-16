"""The client/backend split, and the checkpoint hot-reload cycle.

Production RFT stacks separate two concerns that have very different resource
profiles:

* the **client** is where the agent lives. It runs the loop, calls tools, and
  records trajectories. It is ordinary application code and it is cheap.
* the **backend** does the numerical work. It serves fast inference (vLLM in a
  real deployment) and it trains (GRPO on top of Unsloth in a real deployment).
  After each training step it writes a new LoRA checkpoint, which the inference
  server picks up so the next batch of rollouts is sampled from the improved
  model.

This module keeps that separation with in-process objects. The important part is
the *contract*, not the transport: the client never mutates model parameters, and
the trainer never touches the environment. Swapping these two classes for HTTP
clients against a real backend would not change a line of ``train.py``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .grpo import GRPOConfig, UpdateStats, assign_advantages, grpo_update
from .mcp_server import MCPServer
from .policy import ToolPolicy
from .rollout import Trajectory, rollout_group
from .ruler import assign_rewards
from .tasks import Task


@dataclass
class Checkpoint:
    """What the trainer hands to the inference server after each step."""

    step: int
    path: str
    mean_reward: float
    created_at: float = field(default_factory=time.time)


class InferenceBackend:
    """Serves sampling requests from the current parameters.

    Holds exactly one live policy. ``load_checkpoint`` is the hot-reload: the
    trainer writes a checkpoint, the inference server swaps it in, and every
    subsequent rollout is drawn from the new parameters.
    """

    def __init__(self, policy: ToolPolicy) -> None:
        self.policy = policy
        self.generation = 0
        self.history: List[Checkpoint] = []

    def load_checkpoint(self, checkpoint: Checkpoint, seed: int = 0) -> None:
        self.policy = ToolPolicy.load(checkpoint.path, seed=seed)
        self.generation += 1
        self.history.append(checkpoint)

    def sample_group(
        self,
        server: MCPServer,
        task: Task,
        group_size: int,
        max_steps: int = 5,
        temperature: float = 1.0,
    ) -> List[Trajectory]:
        return rollout_group(
            self.policy,
            server,
            task,
            group_size=group_size,
            max_steps=max_steps,
            temperature=temperature,
        )


class TrainerBackend:
    """Applies GRPO and emits checkpoints."""

    def __init__(
        self,
        policy: ToolPolicy,
        config: Optional[GRPOConfig] = None,
        checkpoint_dir: str = "checkpoints",
    ) -> None:
        self.policy = policy
        self.config = config or GRPOConfig()
        self.checkpoint_dir = checkpoint_dir
        # Frozen at construction: the KL penalty always measures drift from the
        # model we started with, not from the previous step.
        self.reference: Dict[str, List[float]] = policy.snapshot()
        self.step_index = 0

    def train_step(self, trajectories: Sequence[Trajectory]) -> UpdateStats:
        """Apply one update to an already-scored batch.

        Advantages must already be set, and must have been computed *per group*
        by the client. Re-normalising here across the whole batch would compare
        completions of different prompts against each other, which is exactly the
        comparison GRPO is built to avoid.
        """

        return grpo_update(self.policy, self.reference, trajectories, self.config)

    def write_checkpoint(self, mean_reward: float) -> Checkpoint:
        self.step_index += 1
        path = os.path.join(self.checkpoint_dir, "step-{:04d}.json".format(self.step_index))
        self.policy.save(path)
        return Checkpoint(step=self.step_index, path=path, mean_reward=mean_reward)


class AgentClient:
    """The application side: runs episodes and records trajectories.

    The client is the only component that knows about the environment, and the
    only component that knows how rewards were obtained. It hands the trainer a
    scored batch and nothing else.
    """

    def __init__(self, server: MCPServer, judge) -> None:
        self.server = server
        self.judge = judge
        self.collected = 0

    def collect(
        self,
        inference: InferenceBackend,
        tasks: Sequence[Task],
        group_size: int,
        max_steps: int = 5,
        temperature: float = 1.0,
    ) -> List[Trajectory]:
        """Roll out every task, score each group, return the flattened batch.

        Advantages are computed *per group* (inside ``assign_advantages``, called
        by the trainer) rather than across the whole batch, because the group
        mean is only a valid baseline for completions of the same prompt.
        """

        batch: List[Trajectory] = []
        for task in tasks:
            group = inference.sample_group(
                self.server,
                task,
                group_size=group_size,
                max_steps=max_steps,
                temperature=temperature,
            )
            assign_rewards(self.judge, group)
            # Normalise inside the group, before the groups are mixed together.
            assign_advantages(group)
            batch.extend(group)
            self.collected += len(group)
        return batch
