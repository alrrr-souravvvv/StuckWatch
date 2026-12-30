# Evaluation protocol

Written before any warner was scored on any split. Each results file stores this
file's SHA-256. Changes after that point are listed under "Deviations".

## Questions
1. **Primary.** On unseen repositories, at the same false-alarm rate as the
   three-identical-errors rule, does logistic regression catch more failures
   while at least 10 steps remain? It must also beat a step counter.
2. **Difficulty check.** Among runs of the *same issue by the same model*, do scores
   still rank failures above successes?
3. **Next-edit check.** After the same error has appeared n times in a row, how often is
   the issue still solved, compared with other runs of that same issue?

## Definitions
- **Session**: one recorded attempt. **Failure**: `target == False` (hidden tests not passed).
  Failure is not the same as "stuck"; "stuck" needs the human labels in `labels/`.
- **Step**: one agent command plus the output it received.
- **False-alarm rate**: share of *successful sessions* flagged at any step.
- **Catch rate**: share of *all failed sessions* whose first flag comes with >= 10 steps left.
- No flag may be raised on the last step, when there is nothing left to interrupt.
- **Three-identical-errors rule**: the same normalised error three times running among
  error-bearing steps. Views, edits and searches in between do not reset it. A different
  error, or a clean program/test run, does.

## Hidden from every warner
`target`, `exit_status`, `generated_patch`, `eval_logs`, session length, all later steps.

## Data split
By repository, from SHA-256 of the lower-cased name: 60% train, 20% validation, 20% test.
Parser and feature development use 500 sessions drawn at random from training repositories.
Test repositories are scored once, after code and settings are fixed.

## Warners
| Name | Score at each step |
|---|---|
| `rule3` | consecutive identical errors (fires at 3) |
| `strict3` | consecutive identical command + identical error (fires at 3) |
| `clock` | number of steps so far |
| `lr_all` | logistic regression, all counts including step number |
| `lr_window` | logistic regression, last-10-step counts and streaks only, no length information |
| `lr_all_500` | `lr_all` trained on only the 500 development sessions |

Logistic regression: log1p counts, standardised, C=1, balanced classes, each session weighted
equally. No tuning.

## Statistics
- Primary comparison: test catch rate with each score's threshold set so its test false-alarm
  rate equals the rule's (ROC-style; ties randomised). Thresholds chosen on validation are
  reported separately, as the deployable result.
- 95% intervals: 1,000 bootstrap resamples of whole repositories, thresholds re-set each time.
- Within-issue AUROC: AUROC inside each (model, issue) unit with both outcomes, weighted by
  number of success-failure pairs, at steps 10, 20 and 30 among sessions still running.
- **Success criterion**: the interval on (`lr_all` - `rule3`) and on (`lr_all` - `clock`)
  excludes zero. Otherwise the result is reported as negative.

## Deviations
1. *Before test scoring:* scikit-learn 1.10 renamed `C=1` to the equivalent `alpha=1`.
2. *After test scoring:* the test split turned out to contain one repository with 32% of its
   sessions. `without_largest_repo` was added as a robustness check. No model, feature, threshold
   or primary metric was changed.
