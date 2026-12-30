import numpy as np
import pandas as pd

from stuckwatch.data import split_of
from stuckwatch.evaluate import Curve, next_edit, operating_point, pair_counts, session_maxima
from stuckwatch.features import NAMES
from stuckwatch.warners import LogReg, fit


def frame(solved, n_steps, issue="i"):
    n = len(solved)
    issue = [issue] * n if isinstance(issue, str) else issue
    return pd.DataFrame({"solved": np.array(solved, bool), "n_steps": n_steps, "issue": issue,
                         "model": "m", "repo": issue, "start": np.cumsum(n_steps) - n_steps})


def test_maxima_ignore_last_step_and_respect_lead():
    s = np.zeros(20)
    s[19] = 9  # last step: too late for anything
    s[12] = 5  # step 13 of 20: 7 left, a flag but not a useful one
    s[9] = 2  # step 10 of 20: exactly 10 left
    peak, early = session_maxima([s])
    assert peak[0] == 5 and early[0] == 2


def test_curve_matches_direct_count():
    r = np.random.default_rng(0)
    scores = [r.integers(0, 6, r.integers(2, 40)).astype(float) for _ in range(300)]
    solved = r.random(300) < 0.3
    peak, early = session_maxima(scores)
    c = Curve(peak, early, solved)
    x, y = c.points(np.ones(300))
    for h in range(1, 6):
        i = list(c.cuts).index(h) + 1
        assert np.isclose(x[i], (peak[solved] >= h).mean())
        assert np.isclose(y[i], (early[~solved] >= h).mean())


def test_random_scores_give_chance_and_ties_give_half():
    sess = frame([1, 0] * 200, [5] * 400)
    assert pair_counts(sess, np.zeros(400)).eval("wins / pairs").iloc[0] == 0.5
    v = pair_counts(sess, np.random.default_rng(1).random(400)).eval("wins / pairs").iloc[0]
    assert abs(v - 0.5) < 0.1


def test_next_edit_controls_are_same_issue_and_still_running():
    hit = np.array([1.0, 1, 2, 2, 2])
    calm = np.array([1.0, 0, 0, 0, 0])
    short = np.array([1.0, 0])  # finished before step 3, so not a control
    sess = frame([0, 1, 0], [5, 5, 2])
    row = next_edit(sess, [hit, calm, short], n_boot=5, seed=0, upto=2)[1]
    assert row["matched"] == 1 and row["control_solved"]["value"] == 1.0


def test_operating_point_costs():
    sess = frame([0, 1], [20, 20])
    s = np.zeros(20)
    s[4] = 1
    r = operating_point(sess, [s, np.zeros(20)], 1)
    assert r["catch_rate"] == 1 and r["false_alarm_rate"] == 0
    assert r["failed_steps_avoidable"] == 0.75


def test_split_is_by_repo_and_stable():
    assert split_of("pydantic__pydantic") == split_of("pydantic__pydantic")
    got = pd.Series([split_of(f"r{i}") for i in range(5000)]).value_counts(normalize=True)
    assert abs(got["train"] - 0.6) < 0.03


def test_model_learns_and_round_trips(tmp_path):
    r = np.random.default_rng(0)
    sess = frame(r.random(200) < 0.5, [6] * 200)
    X = r.integers(0, 3, (1200, len(NAMES))).astype(np.float32)
    X[:, 0] += np.repeat(~sess.solved.to_numpy(), 6) * 4
    m = fit(sess, X, "all")
    m.save(tmp_path / "m.json")
    assert np.allclose(LogReg.load(tmp_path / "m.json").score(X), m.score(X))
    assert m.coef[0] > 1


def test_reasons_are_high_counts_only():
    m = LogReg(["n_errors", "n_repeat_errors"], [1, 1], [1, 1], [1.0, -1.0], 0)
    row = np.zeros(len(NAMES), dtype=np.float32)
    row[NAMES.index("n_errors")] = 9
    assert [r["feature"] for r in m.reasons(row)] == ["n_errors"]
