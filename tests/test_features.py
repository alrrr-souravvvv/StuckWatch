import numpy as np

from stuckwatch.features import COL, NAMES, session_features
from stuckwatch.schema import Step


def mk(i, kind="run", cmd="python t.py", err="", file="", nf=-1):
    return Step(i, kind, cmd, file=file, error=err, n_failed=nf)


def random_session(n=60, seed=0):
    r = np.random.default_rng(seed)
    kinds = ["run", "test", "edit", "view", "search", "invalid"]
    return [mk(i + 1, r.choice(kinds), f"c{r.integers(8)}", r.choice(["", "E1", "E2"]),
               f"f{r.integers(3)}", int(r.integers(-1, 4))) for i in range(n)]


def test_future_steps_cannot_change_past_features():
    for seed in range(5):
        s = random_session(seed=seed)
        full = session_features(s)
        for k in (1, 7, 30, 59):
            assert np.array_equal(session_features(s[:k]), full[:k])
            other = s[:k] + random_session(seed=seed + 100)
            assert np.array_equal(session_features(other)[:k], full[:k])


def test_streak_survives_edits_and_resets_on_clean_run_or_new_error():
    s = [mk(1, err="A"), mk(2, "edit", "edit 1", file="f"), mk(3, err="A"), mk(4, "view", "open f"),
         mk(5, err="A"), mk(6, err="B"), mk(7, err="B"), mk(8), mk(9, err="B")]
    got = session_features(s)[:, COL["same_error_streak"]].tolist()
    assert got == [1, 1, 2, 2, 3, 1, 2, 0, 1]
    strict = session_features(s)[:, COL["strict_streak"]].tolist()
    assert strict == [1, 0, 1, 0, 1, 1, 2, 0, 1]


def test_window_forgets():
    s = [mk(1, err="A")] + [mk(i, "view", f"open {i}") for i in range(2, 13)]
    col = session_features(s)[:, COL["w_errors"]]
    assert col[9] == 1 and col[10] == 0


def test_no_forbidden_names():
    assert not {"solved", "target", "exit_status", "session_length"} & set(NAMES)
