# mcp-tool-use-rft

Reinforcement fine-tuning for agent **tool use**: point it at an MCP server, and it
generates its own tasks, rolls out groups of attempts, scores them **relatively** with a
judge instead of a hand-written reward function, and improves the policy with **GRPO**.

Runs on the standard library. No GPU, no API key, no labelled data.

```bash
python train.py
```

```
tools advertised : search_docs, read_doc, list_tables, query_table, calculator
tasks            : 18 train / 6 eval
judge            : RubricJudge

 step    reward      eval    calls   errors        kl    clip
----------------------------------------------------------------
    0         -     0.192     5.00     0.00         -       -
   ...
   50     0.951     1.000     2.17     0.00    0.0431    0.18

learned tool ordering (greedy action per state):
  arithmetic|                  -> calculator
  arithmetic|calculator        -> answer
  data|                        -> list_tables
  data|list_tables             -> query_table
  data|list_tables>query_table -> answer
  document|                    -> search_docs
  document|search_docs         -> read_doc
  document|search_docs>read_doc-> answer
```

The exact numbers move with the seed; the shape does not. The agent starts by looping on
one tool until it runs out of budget, and ends up calling the right tools in the right
order and then stopping.

## Why this exists

Supervised fine-tuning teaches a model **what to say**. It collects input/output pairs and
trains the model to imitate them. That works when there is one right answer and you have it
written down.

It works badly for agents. An agent searches, calls APIs, reads results, and decides what to
do next across many steps. What you want it to learn is not a string, it is a *strategy* —
and you usually cannot write the strategy down, because you do not know the best one. What
you can do is let the agent try, tell it which attempts went better, and let it work the
strategy out. That is reinforcement fine-tuning.

Two problems normally stop people there:

**1. Which RL algorithm?** Classic policy-gradient methods need a separate critic network
predicting "how good is this state", which roughly doubles training memory. GRPO deletes the
critic: sample several attempts at the *same* task, and use the group's own mean score as the
baseline. Each attempt's advantage is just how far above or below its siblings it landed.

**2. Where does the reward come from?** This is the harder one. A reward function is a
research project per domain — labelled answers for a document agent, a test suite for a code
agent, a rubric for a support agent. The trick used here is to stop asking for absolute
scores. GRPO normalises within the group, so it only ever needs a *ranking*; and "which of
these four attempts best achieved the goal?" is a question a judge answers far more reliably
than "rate this 0-10". Rewards of 0.3/0.5/0.7 and 30/50/70 produce mathematically identical
updates — there is a test asserting exactly that.

## How it works

```mermaid
flowchart TB
    subgraph client["CLIENT  (your agent code)"]
        TASKS["tasks.py<br/>generate tasks<br/>from advertised tools"]
        LOOP["rollout.py<br/>agent loop"]
        MCP["mcp_server.py<br/>MCP tools"]
        JUDGE["ruler.py<br/>rank the group"]
    end

    subgraph backend["BACKEND  (inference + training)"]
        INF["InferenceBackend<br/>samples completions"]
        GRPO["grpo.py<br/>normalise + clipped update"]
        CKPT[("checkpoint")]
    end

    TASKS --> LOOP
    INF -->|"1. sample N completions"| LOOP
    LOOP <-->|"2. tool calls / results"| MCP
    LOOP -->|"3. trajectories"| JUDGE
    JUDGE -->|"4. relative scores"| GRPO
    GRPO -->|"5. update policy"| CKPT
    CKPT -->|"6. hot-reload"| INF
```

One pass round that loop is one training step, and step 6 is why the next batch of
trajectories is drawn from a slightly better agent than the last one.

The **trajectory** is the unit of currency. It is the full history of one run: every state
the policy saw, every tool it called with what arguments, what came back, and the
log-probability the policy assigned to each choice *at sampling time*. That last field is not
bookkeeping — the clipped surrogate objective needs the ratio between the current policy's
probability and the probability under the policy that did the sampling, so it has to be
captured during the rollout.

### The two halves

The client/backend split mirrors how these systems are deployed. The client is ordinary
application code: it runs the agent, calls tools, and is cheap. The backend does the
numerical work: it serves fast inference and it trains, and after every training step it
writes a checkpoint that the inference side picks up. The client never mutates model
parameters and the trainer never touches the environment, so replacing either half with an
HTTP client against a real service changes nothing in `train.py`.

## Code map

| File | Responsibility |
|---|---|
| `rft/mcp_server.py` | The environment. `MockMCPServer` is a deterministic five-tool server (document search/read, table list/query, calculator) fast enough for thousands of episodes; `RemoteMCPServer` is the adapter for a live MCP endpoint. Everything downstream is written against the `MCPServer` protocol, so swapping them is one line. |
| `rft/tasks.py` | Task generation. Calls `list_tools()` and emits scenarios that exercise the tools actually present — a server with no `calculator` never produces arithmetic tasks. Also the train/eval split. |
| `rft/policy.py` | The trainable model: a tabular softmax policy over tool choices, keyed by task family plus recent history. Sampling returns the action *and its log-probability*; parameters save/load as checkpoints; `snapshot()` freezes the reference copy for the KL penalty. `fill_arguments` fills tool arguments deterministically so all learning pressure lands on tool selection and ordering. |
| `rft/rollout.py` | The agent loop. `Trajectory`/`Step` data model, `rollout_group` (the "sample a group" step), `greedy_rollout` for evaluation, and `transcript()` — the plain-text rendering an LLM judge is shown. |
| `rft/ruler.py` | Reward assignment. `RubricJudge` scores completion, tool-sequence correctness, error-freedom and efficiency offline and deterministically. `LLMJudge` shows a whole group to a judge model and asks it to score each attempt 0-1, falling back to the rubric if the call fails. |
| `rft/grpo.py` | The optimiser. `group_advantages` (normalise within the group) and `grpo_update` (PPO-style clipped surrogate plus a k3 KL penalty back to the frozen reference). |
| `rft/backend.py` | The client/backend split: `InferenceBackend` (serves sampling, hot-reloads checkpoints), `TrainerBackend` (applies GRPO, writes checkpoints), `AgentClient` (collects and scores batches). |
| `train.py` | The CLI that wires the seven steps together and prints the training table. |
| `tests/` | Component tests plus end-to-end tests asserting that held-out reward actually improves. |

## Design notes worth knowing

**Advantages are computed per group, never across the batch.** The group mean is only a
valid baseline for completions of the *same* prompt. `AgentClient.collect` normalises inside
each group before the groups are concatenated, and `TrainerBackend.train_step` deliberately
does not re-normalise.

**Evaluation does not use the training judge.** If the same judge both supplies the reward
and reports the score, the number goes up whenever the policy learns to please the judge —
which is the failure the metric exists to catch. Evaluation always uses the fixed offline
rubric and greedy (temperature 0) rollouts on held-out tasks.

**The rubric refuses to reward an ungrounded answer.** Without that, "answer immediately" is a
local optimum that outscores an honest but clumsy attempt, and the policy collapses into it.
This is a small, concrete instance of the general problem that reward-free judging is meant to
soften rather than eliminate.

**The policy is tabular, not a transformer.** That is the one place this departs from a
production stack, and it is on purpose: with a 3B model and LoRA adapters you cannot watch the
update work, and you cannot run it on a laptop. Everything around the policy — trajectories,
group sampling, relative scoring, the clipped objective, the KL anchor, checkpoint hot-reload
— is the real structure.

## Running it

```bash
pip install -r requirements.txt

python train.py                       # train against the bundled mock server
python train.py --steps 100 --group-size 16
python train.py --judge llm           # use a real judge model (see below)

pytest -q                             # component + end-to-end tests
```

Useful flags: `--group-size` (completions per task — larger groups give a lower-variance
baseline), `--temperature` (exploration during rollouts), `--kl-beta` (how hard the policy is
anchored to its starting point), `--clip-epsilon` (trust region width).

### Using a real judge model

`--judge llm` reads its configuration from the environment, so no credential is ever written
to disk:

```bash
export RFT_JUDGE_API_KEY=...            # required
export RFT_JUDGE_BASE_URL=https://api.openai.com/v1   # optional
export RFT_JUDGE_MODEL=gpt-4o-mini                    # optional
python train.py --judge llm
```

Any OpenAI-compatible chat-completions endpoint works, including a local server. If the key
is absent or a call fails, training continues on the offline rubric and says so at the end
rather than stalling.

### Training against a real MCP server

Replace `MockMCPServer()` in `train.py` with `RemoteMCPServer(session)`, where `session` is
anything exposing `list_tools()` and `call_tool(name, arguments)` — for example a session
from the `mcp` Python SDK behind a small synchronous shim. Nothing else changes. Expect it to
be far slower: a live server is a poor fit for an inner loop that runs thousands of episodes,
so it is usually the evaluation path rather than the training path.

## Scaling this up

To do this against an actual language model, keep every component here except `policy.py`
and the update in `grpo.py`, and hand those to a framework that can train a real model with
GRPO over multi-turn tool-calling trajectories:

- [ART (Agent Reinforcement Trainer)](https://github.com/OpenPipe/ART) — GRPO for Python
  agents, with native support for tool calls and multi-turn conversations, integrations for
  LangGraph, CrewAI and ADK, and a backend built on vLLM for inference and Unsloth for
  training. Its RULER component is the reward-free relative judging that `ruler.py` models.
- [A worked notebook training a 3B model on MCP tool use](https://github.com/patchy631/ai-engineering-hub/tree/main/art_mcp_rl)
  — same shape as this repository, with a real model behind it.

## References

- [DeepSeekMath: pushing the limits of mathematical reasoning](https://arxiv.org/abs/2402.03300) — introduces GRPO
- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) — the clipped surrogate objective
- [Model Context Protocol](https://modelcontextprotocol.io/) — the tool interface being trained against
