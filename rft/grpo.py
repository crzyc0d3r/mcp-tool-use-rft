"""Group Relative Policy Optimisation.

The idea that makes GRPO cheap: drop the value network. Ordinary policy-gradient
methods train a second model to predict "how good is this state", and subtract
that prediction as a baseline to reduce variance. GRPO instead samples a *group*
of completions for the same prompt and uses the group's own mean as the baseline.
No critic, no reward model, half the memory.

Per prompt the algorithm is four steps:

1. sample a group of N completions from the current policy
2. score each one
3. normalise within the group -> each completion's advantage is how far above or
   below the group mean it landed, in units of the group's own spread
4. update the policy so above-average behaviour becomes more likely

Step 3 is why only *relative* scores are needed. Rewards of 0.3/0.5/0.7 and
30/50/70 normalise to identical advantages, so a judge that ranks reliably but
calibrates poorly is good enough.

The update itself is the PPO-style clipped surrogate with a KL penalty back to a
frozen reference policy, which is what stops the model drifting into degenerate
behaviour that happens to score well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .policy import ToolPolicy, log_softmax, softmax
from .rollout import Trajectory

_EXP_CLAMP = 20.0


def group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """Normalise rewards within one group.

    A group where every completion scored the same carries no learning signal, so
    it yields all-zero advantages rather than dividing by ~0.
    """

    count = len(rewards)
    if count == 0:
        return []
    mean = sum(rewards) / count
    variance = sum((value - mean) ** 2 for value in rewards) / count
    std = math.sqrt(variance)
    if std < 1e-9:
        return [0.0 for _ in rewards]
    return [(value - mean) / (std + eps) for value in rewards]


def assign_advantages(trajectories: Sequence[Trajectory]) -> List[float]:
    """Compute and attach group-relative advantages in place."""

    advantages = group_advantages([t.reward for t in trajectories])
    for trajectory, advantage in zip(trajectories, advantages):
        trajectory.advantage = advantage
    return advantages


@dataclass
class GRPOConfig:
    learning_rate: float = 0.35
    clip_epsilon: float = 0.2
    kl_beta: float = 0.02
    inner_epochs: int = 2


@dataclass
class UpdateStats:
    steps: int = 0
    objective: float = 0.0
    kl: float = 0.0
    clipped_fraction: float = 0.0


def _safe_exp(value: float) -> float:
    return math.exp(max(-_EXP_CLAMP, min(_EXP_CLAMP, value)))


def grpo_update(
    policy: ToolPolicy,
    reference: Dict[str, List[float]],
    trajectories: Sequence[Trajectory],
    config: GRPOConfig,
) -> UpdateStats:
    """Apply one GRPO update from a batch of scored trajectories.

    ``reference`` is a frozen snapshot of the policy logits taken before training
    began; it anchors the KL penalty. States absent from the snapshot are treated
    as uniform, which is what they were at initialisation.
    """

    stats = UpdateStats()
    active = [t for t in trajectories if abs(t.advantage) > 1e-12 and t.steps]
    if not active:
        return stats

    total_steps = sum(len(t.steps) for t in active)
    if total_steps == 0:
        return stats

    for _ in range(max(1, config.inner_epochs)):
        gradients: Dict[str, List[float]] = {}
        clipped = 0
        objective_sum = 0.0
        kl_sum = 0.0

        for trajectory in active:
            advantage = trajectory.advantage
            for step in trajectory.steps:
                row = policy.row(step.state)
                probabilities = softmax(row)
                log_probabilities = log_softmax(row)
                action_index = policy.index[step.action]

                new_log_prob = log_probabilities[action_index]
                ratio = _safe_exp(new_log_prob - step.old_log_prob)

                low = 1.0 - config.clip_epsilon
                high = 1.0 + config.clip_epsilon
                unclipped = ratio * advantage
                clipped_value = min(max(ratio, low), high) * advantage

                if unclipped <= clipped_value:
                    # The unclipped branch is the minimum, so it carries the gradient.
                    coefficient = ratio * advantage
                    objective_sum += unclipped
                else:
                    # Clipped: this step is outside the trust region, no gradient.
                    coefficient = 0.0
                    objective_sum += clipped_value
                    clipped += 1

                reference_row = reference.get(step.state)
                if reference_row is None:
                    reference_log_prob = -math.log(len(policy.actions))
                else:
                    reference_log_prob = log_softmax(reference_row)[action_index]

                delta = max(-_EXP_CLAMP, min(_EXP_CLAMP, reference_log_prob - new_log_prob))
                # k3 estimator: always non-negative, low variance.
                kl_sum += _safe_exp(delta) - delta - 1.0
                coefficient += config.kl_beta * (_safe_exp(delta) - 1.0)

                if step.state not in gradients:
                    gradients[step.state] = [0.0 for _ in policy.actions]
                gradient_row = gradients[step.state]
                for j, probability in enumerate(probabilities):
                    indicator = 1.0 if j == action_index else 0.0
                    gradient_row[j] += coefficient * (indicator - probability)

        scale = config.learning_rate / float(total_steps)
        for state, gradient_row in gradients.items():
            row = policy.row(state)
            for j, value in enumerate(gradient_row):
                row[j] += scale * value

        stats.steps = total_steps
        stats.objective = objective_sum / total_steps
        stats.kl = kl_sum / total_steps
        stats.clipped_fraction = clipped / float(total_steps)

    return stats
