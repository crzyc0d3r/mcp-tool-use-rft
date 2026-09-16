"""The trainable model.

A real stack fine-tunes a 3B transformer with LoRA adapters. That needs a GPU,
and it hides the learning signal behind a lot of machinery. This module keeps the
*interface* of a trainable policy and replaces the transformer with a tabular
softmax policy over tool choices, so the GRPO update below is a real policy
gradient on real sampled trajectories that you can watch converge in seconds on a
CPU.

What is faithful to the real thing:

* the policy is stochastic and temperature-controlled;
* sampling returns the log-probability of the action actually taken, which is
  what the clipped surrogate needs later;
* parameters are checkpointed to disk and hot-reloaded by the inference backend,
  the same lifecycle a LoRA adapter has;
* a frozen *reference* copy is kept for the KL penalty.

What is not: there is no language model here. Tool *arguments* are filled
deterministically (see ``fill_arguments``) so that all of the learning pressure
lands on tool selection and ordering, which is the part of agent behaviour that
reinforcement fine-tuning is actually good at fixing.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Sequence, Tuple

ANSWER = "answer"


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    temperature = max(temperature, 1e-6)
    scaled = [value / temperature for value in logits]
    highest = max(scaled)
    exps = [math.exp(value - highest) for value in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def log_softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    temperature = max(temperature, 1e-6)
    scaled = [value / temperature for value in logits]
    highest = max(scaled)
    shifted = [value - highest for value in scaled]
    log_total = math.log(sum(math.exp(value) for value in shifted))
    return [value - log_total for value in shifted]


class ToolPolicy:
    """A tabular softmax policy over ``actions``, keyed by a state string."""

    def __init__(self, actions: Sequence[str], seed: int = 0) -> None:
        if ANSWER not in actions:
            actions = list(actions) + [ANSWER]
        self.actions: List[str] = list(actions)
        self.index: Dict[str, int] = {name: i for i, name in enumerate(self.actions)}
        self.logits: Dict[str, List[float]] = {}
        self.rng = random.Random(seed)

    # -- parameters --------------------------------------------------------- #

    def row(self, state: str) -> List[float]:
        """Return (creating if needed) the logit row for ``state``."""

        if state not in self.logits:
            self.logits[state] = [0.0 for _ in self.actions]
        return self.logits[state]

    def distribution(self, state: str, temperature: float = 1.0) -> List[float]:
        return softmax(self.row(state), temperature)

    def log_prob(self, state: str, action: str, temperature: float = 1.0) -> float:
        return log_softmax(self.row(state), temperature)[self.index[action]]

    # -- sampling ----------------------------------------------------------- #

    def sample(self, state: str, temperature: float = 1.0) -> Tuple[str, float]:
        """Sample one action; return it with its log-probability."""

        probabilities = self.distribution(state, temperature)
        draw = self.rng.random()
        cumulative = 0.0
        chosen = len(probabilities) - 1
        for i, probability in enumerate(probabilities):
            cumulative += probability
            if draw <= cumulative:
                chosen = i
                break
        action = self.actions[chosen]
        return action, math.log(max(probabilities[chosen], 1e-12))

    def greedy(self, state: str) -> str:
        row = self.row(state)
        best = max(range(len(row)), key=lambda i: row[i])
        return self.actions[best]

    # -- checkpointing ------------------------------------------------------ #

    def snapshot(self) -> Dict[str, List[float]]:
        """A deep copy of the parameters, used as the frozen reference policy."""

        return {state: list(row) for state, row in self.logits.items()}

    def save(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"actions": self.actions, "logits": self.logits}, handle, indent=2)

    @classmethod
    def load(cls, path: str, seed: int = 0) -> "ToolPolicy":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        policy = cls(payload["actions"], seed=seed)
        policy.logits = {state: list(row) for state, row in payload["logits"].items()}
        return policy


def state_key(task_kind: str, history: Sequence[str]) -> str:
    """The policy's view of the world: task family plus the last two tool calls.

    Truncating history keeps the table small and makes the learned behaviour
    readable - you can print the table and see the tool ordering it discovered.
    """

    recent = list(history)[-2:]
    return "{}|{}".format(task_kind, ">".join(recent))


def fill_arguments(tool: str, prompt: str, observations: Sequence[str]) -> Dict[str, str]:
    """Deterministically construct arguments for a tool call.

    In a real stack the language model emits these. Holding them fixed isolates
    the credit assignment: any reward change during training is attributable to
    which tools were chosen and in what order.
    """

    last = observations[-1] if observations else ""

    if tool == "search_docs":
        return {"query": prompt}
    if tool == "read_doc":
        # Take the first document id the previous observation offered.
        for token in last.replace(",", " ").split():
            if token.startswith("doc-"):
                return {"doc_id": token}
        return {"doc_id": ""}
    if tool == "list_tables":
        return {}
    if tool == "query_table":
        table, column = "", ""
        cleaned = prompt.rstrip("?. ").split()
        for token in cleaned:
            if "." in token:
                table, _, column = token.partition(".")
        return {"table": table, "column": column}
    if tool == "calculator":
        expression = prompt
        if "Compute" in expression:
            expression = expression.split("Compute", 1)[1]
        return {"expression": expression.strip().rstrip(".")}
    return {}
