# stuckwatch

**Can you tell early that a coding agent is stuck?** An agent hits the same error three times.
Should you step in, or might the next edit fix it?

stuckwatch replays 80,035 recorded SWE-agent sessions, raises a warning using only the steps seen
so far, and measures whether that warning deserves your attention.

## What we found

Test set: 19,702 sessions from 239 repositories the model never saw. All warners are compared at
the same false-alarm rate, the 8.7% of successful runs that the simple rule interrupts.

| Warner | Failures caught with at least 10 steps left (95% interval) |
|---|---|
| Three identical errors in a row | 21.1% (16.2 to 24.6) |
| Just counting steps | 26.5% (16.5 to 33.0) |
| Logistic regression on recent behaviour only | 28.6% (20.6 to 34.3) |
| **Logistic regression on all counts** | **30.7% (22.2 to 36.7)** |

1. **The model beats the three-errors rule** by 9.6 points (5.4 to 12.5), and a plain step counter
   by 4.2 points (2.3 to 7.9). Both intervals exclude zero, which was the success criterion fixed
   in advance.
2. **A step counter does at least as well as the popular rule.** Always compare against one.
3. **Most of the signal is not about the run itself.** Comparing runs of the *same issue*, the model
   ranks a failure above a success only 56% of the time at step 10 and 62% at step 30, where 50% is
   a coin flip.
4. **Is the next edit likely to fix it?** After three identical errors, 77% of sessions go on to
   reach four. Only 6.2% are eventually solved. But runs of the same issue at the same step
   *without* the streak are solved only 9.0% of the time, so the streak itself costs about 3 points.
   Most of the bad odds come from the issue being hard.

**In use**, with the warning level chosen on separate repositories, the model catches 26.2% of
failures with at least 10 steps left and interrupts 6.5% of successful runs. Stopping at every
warning would skip 35% of the steps spent in failed runs and lose 222 of 3,436 successes.

**These results measure failure, not "stuck".** Checking that a warning really means "stuck" needs
human labels, which have not been collected yet. See [Label sessions](#label-sessions).

## Try it

Open [docs/index.html](docs/index.html) to replay six sessions step by step. No install needed.

Reproduce every number (needs [uv](https://docs.astral.sh/uv/), 1.1 GB of disk, no GPU, no API key):

```bash
uv sync
```

```bash
uv run stuckwatch all
```

After the download this takes about a minute on a 10-core laptop. Results go to `results/`.

## How it works

```
raw logs -> swe_agent.py -> Steps -> features.py -> warners.py -> evaluate.py -> results/*.json
            (adapter)       (schema)  (past only)    (scores)      (statistics)   pages.py -> HTML
```

- **Parsing** turns each log into steps: the command, the error if any, and test counts. It knows
  that reading code containing `ValueError` is not an error.
- **Features** are 31 counts such as repeated commands, identical errors and changes in failing
  tests. They are computed as a stream. A test confirms that later steps cannot change earlier counts.
- **Evaluation** follows [docs/PROTOCOL.md](docs/PROTOCOL.md), written before any scoring. Later
  changes are listed there.

To support another agent, write one function that turns its log into `Step` objects
([schema.py](src/stuckwatch/schema.py)).

## Label sessions

```bash
uv run stuckwatch label-sheet
```

Open `labels/label.html`. It shows 100 sessions without the outcome or any warning. Export the CSV,
then compare it with the warners:

```bash
uv run stuckwatch score-labels labels/labels.csv
```

Pass a second person's CSV as well to get their agreement (Cohen's kappa). Don't open
`labels/key.csv` first: it contains the answers.

## Limits

- One agent framework (SWE-agent) and three Llama models from 2024. Newer agents may fail differently.
- This agent rarely runs test suites, so "changes in test results" carries almost no weight here.
- Some repeated errors are quirks of this agent, such as typing `open.dvc/config` without the space.
- The error parser was checked by reading samples from the development sessions, not by independent
  annotators. About 3% of program runs were estimated to contain an error it misses.
- One repository, pydantic, is 32% of the test sessions. Without it the model still leads the rule by
  7.6 points and the step counter by 5.7.
- Replays cannot show what a developer would do with a warning, or whether stepping in would help.
- Counts overlap, so single model weights should not be read as causes.

## Prior work

Predicting failure from partial runs is not new. Closest work, as of December 2026:

| Work | What it does | What differs here |
|---|---|---|
| [Disentangling Task Difficulty](https://arxiv.org/abs/2610.05572) | Shows failure predictors mostly detect hard tasks | We use its same-issue test and apply it to simple warning rules |
| [Continue or Restart?](https://arxiv.org/abs/2610.35971) | Finds little same-task signal early on, and that restarting loses to continuing | We study warnings for a person, not automatic restarts |
| [Fail-Fast, Restart-Smart](https://arxiv.org/abs/2608.03222) | Fine-tunes a small language model as a monitor | We use counts that run on any laptop, and test an error rule |
| [Automata from Agent Traces](https://arxiv.org/abs/2608.23670) | Learns state machines from traces | We split by repository and match on issue |
| [OpenHands stuck detector](https://docs.openhands.dev/sdk/guides/agent-stuck-detector) | Ships fixed repetition thresholds, including three repeated errors | We measure how a similar rule performs |

In the four papers we did not find a comparison with a repeated-error rule or human "stuck" labels.
This was a targeted search, not a systematic review.

## Data and licence

Sessions: [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories),
CC BY 4.0, pinned by revision and checked by hash. Raw data is not stored in this repository. The
replay page contains six shortened sessions with emails and keys redacted. Commands found in logs are
only read, never run. Code: MIT.
