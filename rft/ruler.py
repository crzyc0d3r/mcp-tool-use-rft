"""Reward assignment without a hand-written reward function.

Writing a reward function is the part of RL that does not generalise. A document
agent needs labelled answers, a code agent needs a test suite, a support agent
needs a rubric - each one is its own engineering project, and none of them
transfers to the next task.

The alternative implemented here scores a *group* of trajectories relatively
rather than absolutely, on the observation that an LLM asked "rate this 0-10" is
inconsistent, while the same LLM asked "which of these four attempts best
achieved the goal?" is far more reliable. Because the optimiser only consumes
group-relative advantages, absolute reward scale is irrelevant - scores of
0.3/0.5/0.7 and 30/50/70 produce identical updates. There is a test for exactly
that invariance.

Two judges are provided:

``RubricJudge``  (default, offline, no network, deterministic)
    Scores completion, tool-sequence correctness, error-freedom and efficiency.
    It consults ``Task.reference_tools``, so it is a stand-in rather than the
    real article - but it makes the repository runnable with no API key and it
    produces exactly the same *interface* the LLM judge produces.

``LLMJudge``  (opt-in, needs an OpenAI-compatible endpoint)
    Shows the judge model all transcripts in a group at once and asks it to
    score each from 0 to 1. No labels, no reference tools, no rubric per task.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import List, Sequence

from .rollout import Trajectory

MAX_USEFUL_CALLS = 4


class RubricJudge:
    """Deterministic offline scorer in [0, 1]."""

    def __init__(self, max_useful_calls: int = MAX_USEFUL_CALLS) -> None:
        self.max_useful_calls = max(1, int(max_useful_calls))

    def score(self, trajectories: Sequence[Trajectory]) -> List[float]:
        return [self._score_one(trajectory) for trajectory in trajectories]

    def _score_one(self, trajectory: Trajectory) -> float:
        reference = list(trajectory.task.reference_tools)
        calls = trajectory.tool_calls

        # Did the run terminate on its own rather than hit the step limit - and
        # did it gather any evidence before doing so? Withholding completion
        # credit from an ungrounded answer matters: without it, "answer
        # immediately" is a local optimum that scores better than an honest but
        # clumsy attempt, and the policy will happily collapse into it.
        grounded = bool(trajectory.observations) or not reference
        completion = 0.35 if (trajectory.finished and grounded) else 0.0

        # Were the expected tools used, in the expected relative order?
        matched = 0
        cursor = 0
        for tool in calls:
            if cursor < len(reference) and tool == reference[cursor]:
                matched += 1
                cursor += 1
        sequence = 0.45 * (matched / len(reference)) if reference else 0.45

        # Every failed tool call is wasted budget and a sign of a bad plan.
        errors = trajectory.failed_calls
        error_free = 0.10 if errors == 0 else max(0.0, 0.10 - 0.05 * errors)

        # Efficiency: prefer the shortest run that still did the work.
        overshoot = max(0, len(calls) - len(reference))
        efficiency = 0.10 * max(0.0, 1.0 - overshoot / float(self.max_useful_calls))

        return round(completion + sequence + error_free + efficiency, 6)


class LLMJudge:
    """RULER-style judge backed by an OpenAI-compatible chat completions API.

    Configuration comes from the environment so that no credential ever reaches
    the repository:

        RFT_JUDGE_BASE_URL   default https://api.openai.com/v1
        RFT_JUDGE_API_KEY    required
        RFT_JUDGE_MODEL      default gpt-4o-mini

    If the call fails for any reason the judge falls back to ``RubricJudge``
    rather than stalling a training run.
    """

    SYSTEM_PROMPT = (
        "You grade attempts by an AI agent at a task. You will see the task and "
        "several independent attempts. Judge only how well each attempt achieved "
        "the task's goal: whether it gathered the right evidence, avoided wasted "
        "or failed tool calls, and finished. Do not reward verbosity. "
        "Reply with JSON only, of the form {\"scores\": [0.0, ...]}, one score "
        "between 0 and 1 per attempt, in the order given. Scores are comparative: "
        "spread them out so the ranking is unambiguous."
    )

    def __init__(self, timeout: float = 30.0) -> None:
        self.base_url = os.environ.get("RFT_JUDGE_BASE_URL", "https://api.openai.com/v1")
        self.api_key = os.environ.get("RFT_JUDGE_API_KEY", "")
        self.model = os.environ.get("RFT_JUDGE_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.fallback = RubricJudge()
        self.fallback_count = 0

    def available(self) -> bool:
        return bool(self.api_key)

    def score(self, trajectories: Sequence[Trajectory]) -> List[float]:
        if not trajectories:
            return []
        if not self.available():
            self.fallback_count += 1
            return self.fallback.score(trajectories)
        try:
            scores = self._request(trajectories)
        except Exception:
            self.fallback_count += 1
            return self.fallback.score(trajectories)
        if len(scores) != len(trajectories):
            self.fallback_count += 1
            return self.fallback.score(trajectories)
        return [min(1.0, max(0.0, float(value))) for value in scores]

    def _request(self, trajectories: Sequence[Trajectory]) -> List[float]:
        blocks = []
        for i, trajectory in enumerate(trajectories, start=1):
            blocks.append("=== ATTEMPT {} ===\n{}".format(i, trajectory.transcript()))
        user_prompt = "\n\n".join(blocks)

        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer {}".format(self.api_key),
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        return _parse_scores(text)


def _parse_scores(text: str) -> List[float]:
    """Pull a score list out of a judge reply, tolerating fenced code blocks."""

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            values = parsed.get("scores")
            if isinstance(values, list):
                return [float(value) for value in values]
        except (ValueError, TypeError):
            pass
    return [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", text)]


def assign_rewards(judge, trajectories: Sequence[Trajectory]) -> List[float]:
    """Score a group and write the scores onto the trajectories in place."""

    scores = judge.score(trajectories)
    for trajectory, score in zip(trajectories, scores):
        trajectory.reward = score
    return scores
