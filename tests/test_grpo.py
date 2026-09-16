"""Tests for the optimiser: group normalisation and the clipped update."""

from rft.grpo import GRPOConfig, assign_advantages, group_advantages, grpo_update
from rft.policy import ToolPolicy
from rft.rollout import Step, Trajectory
from rft.tasks import Task

TOOLS = ["search_docs", "read_doc"]


def _trajectory(action: str, advantage: float, state: str = "document|") -> Trajectory:
    task = Task(kind="document", prompt="q", reference_tools=("search_docs", "read_doc"))
    trajectory = Trajectory(
        task=task,
        steps=[Step(state=state, action=action, old_log_prob=-1.0986122886681098)],
    )
    trajectory.advantage = advantage
    return trajectory


def test_advantages_are_zero_mean():
    advantages = group_advantages([0.1, 0.4, 0.9, 0.6])
    assert abs(sum(advantages)) < 1e-9


def test_advantages_are_scale_invariant():
    """The whole reason a ranking judge is good enough."""

    small = group_advantages([0.3, 0.5, 0.7])
    large = group_advantages([30.0, 50.0, 70.0])
    for a, b in zip(small, large):
        assert abs(a - b) < 1e-6


def test_advantages_are_shift_invariant():
    base = group_advantages([0.2, 0.5, 0.8])
    shifted = group_advantages([10.2, 10.5, 10.8])
    for a, b in zip(base, shifted):
        assert abs(a - b) < 1e-6


def test_uniform_group_carries_no_signal():
    assert group_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]


def test_assign_advantages_writes_onto_trajectories():
    group = [_trajectory("search_docs", 0.0) for _ in range(3)]
    for trajectory, reward in zip(group, [0.2, 0.5, 0.8]):
        trajectory.reward = reward
    assign_advantages(group)
    assert group[0].advantage < 0 < group[2].advantage


def test_positive_advantage_raises_the_chosen_logit():
    policy = ToolPolicy(TOOLS)
    state = "document|"
    trajectory = _trajectory("search_docs", advantage=1.0, state=state)
    before = list(policy.row(state))

    grpo_update(policy, {}, [trajectory], GRPOConfig(kl_beta=0.0, inner_epochs=1))

    after = policy.row(state)
    chosen = policy.index["search_docs"]
    assert after[chosen] > before[chosen]
    for name in TOOLS[1:]:
        assert after[policy.index[name]] < before[policy.index[name]]


def test_negative_advantage_lowers_the_chosen_logit():
    policy = ToolPolicy(TOOLS)
    state = "document|"
    trajectory = _trajectory("read_doc", advantage=-1.0, state=state)

    grpo_update(policy, {}, [trajectory], GRPOConfig(kl_beta=0.0, inner_epochs=1))

    assert policy.row(state)[policy.index["read_doc"]] < 0.0


def test_zero_advantage_is_a_no_op():
    policy = ToolPolicy(TOOLS)
    state = "document|"
    trajectory = _trajectory("search_docs", advantage=0.0, state=state)

    stats = grpo_update(policy, {}, [trajectory], GRPOConfig())

    assert stats.steps == 0
    assert state not in policy.logits


def test_kl_penalty_pulls_back_towards_the_reference():
    """A policy already far from the reference should be dragged back."""

    policy = ToolPolicy(TOOLS)
    state = "document|"
    chosen = policy.index["search_docs"]
    policy.row(state)[chosen] = 4.0  # far from the uniform reference
    reference = {state: [0.0 for _ in policy.actions]}

    trajectory = _trajectory("search_docs", advantage=0.0, state=state)
    trajectory.advantage = 1e-6  # tiny, so the KL term dominates
    before = policy.row(state)[chosen]

    grpo_update(
        policy,
        reference,
        [trajectory],
        GRPOConfig(learning_rate=1.0, kl_beta=5.0, inner_epochs=1),
    )

    assert policy.row(state)[chosen] < before
