"""Reinforcement fine-tuning of an agent policy for MCP tool use.

The package is split the way a real RFT stack is split:

    rft.mcp_server  - the environment (an MCP server exposing tools)
    rft.tasks       - task generation from the server's advertised tools
    rft.policy      - the trainable model
    rft.rollout     - the agent loop that produces Trajectories
    rft.ruler       - the reward-model-free judge
    rft.grpo        - the optimiser
    rft.backend     - the client/backend split and checkpoint hot-reload
"""

__all__ = [
    "mcp_server",
    "tasks",
    "policy",
    "rollout",
    "ruler",
    "grpo",
    "backend",
]
