"""Tests for the judge: ordering, the ungrounded-answer trap, and parsing."""

from rft.policy import ANSWER
from rft.rollout import Step, Trajectory
from rft.ruler import LLMJudge, RubricJudge, _parse_scores, assign_rewards
from rft.tasks import Task

DOC_TASK = Task(
    kind="document",
    prompt="How long are raw request logs retained?",
    reference_tools=("search_docs", "read_doc"),
)


def _build(actions, observations=None, finished=True, errors=()):
    """Assemble a trajectory from a list of tool names."""

    observations = observations or {}
    steps = []
    for action in actions:
        if action == ANSWER:
            steps.append(Step(state="document|", action=ANSWER, old_log_prob=-1.0))
            continue
        ok = action not in errors
        steps.append(
            Step(
                state="document|",
                action=action,
                old_log_prob=-1.0,
                ok=ok,
                observation=observations.get(action, "result" if ok else ""),
                error="" if ok else "boom",
            )
        )
    return Trajectory(task=DOC_TASK, steps=steps, finished=finished)


def test_correct_sequence_scores_highest():
    judge = RubricJudge()
    best = _build(["search_docs", "read_doc", ANSWER])
    assert judge.score([best])[0] == 1.0


def test_partial_sequence_beats_no_sequence():
    judge = RubricJudge()
    partial = _build(["search_docs", ANSWER])
    wrong = _build(["calculator", ANSWER])
    assert judge.score([partial])[0] > judge.score([wrong])[0]


def test_answering_with_no_evidence_is_not_rewarded():
    """The local optimum the rubric has to close off."""

    judge = RubricJudge()
    empty = _build([ANSWER])
    looping = _build(["search_docs", "search_docs", "search_docs"], finished=False)
    assert judge.score([empty])[0] < judge.score([looping])[0]


def test_failed_calls_are_penalised():
    judge = RubricJudge()
    clean = _build(["search_docs", "read_doc", ANSWER])
    broken = _build(["search_docs", "read_doc", ANSWER], errors=("read_doc",))
    assert judge.score([broken])[0] < judge.score([clean])[0]


def test_wasted_calls_are_penalised():
    judge = RubricJudge()
    tight = _build(["search_docs", "read_doc", ANSWER])
    padded = _build(["search_docs", "read_doc", "list_tables", "calculator", ANSWER])
    assert judge.score([padded])[0] < judge.score([tight])[0]


def test_unfinished_runs_lose_completion_credit():
    judge = RubricJudge()
    finished = judge.score([_build(["search_docs", "read_doc", ANSWER])])[0]
    truncated = judge.score([_build(["search_docs", "read_doc"], finished=False)])[0]
    assert abs((finished - truncated) - 0.35) < 1e-9


def test_scores_stay_in_range():
    judge = RubricJudge()
    for actions in ([], [ANSWER], ["calculator"] * 5, ["search_docs", "read_doc", ANSWER]):
        score = judge.score([_build(list(actions))])[0]
        assert 0.0 <= score <= 1.0


def test_assign_rewards_writes_onto_trajectories():
    judge = RubricJudge()
    group = [_build(["search_docs", "read_doc", ANSWER]), _build([ANSWER])]
    assign_rewards(judge, group)
    assert group[0].reward > group[1].reward


def test_llm_judge_falls_back_without_credentials(monkeypatch):
    monkeypatch.delenv("RFT_JUDGE_API_KEY", raising=False)
    judge = LLMJudge()
    group = [_build(["search_docs", "read_doc", ANSWER]), _build([ANSWER])]
    scores = judge.score(group)
    assert judge.fallback_count == 1
    assert scores[0] > scores[1]


def test_parse_scores_handles_a_fenced_reply():
    reply = 'Here you go:\n```json\n{"scores": [0.9, 0.2, 0.55]}\n```'
    assert _parse_scores(reply) == [0.9, 0.2, 0.55]


def test_parse_scores_falls_back_to_bare_numbers():
    assert _parse_scores("attempt 1: 0.8, attempt 2: 0.1") == [1.0, 0.8, 2.0, 0.1]
