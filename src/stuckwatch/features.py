"""Counts computed after every step, from that step and earlier ones only."""
from collections import Counter, deque

import numpy as np

from .schema import Step

WINDOW = 10
STREAKS = ["same_error_streak", "strict_streak", "error_streak", "since_new_command",
           "since_clean_run"]
RECENT = ["w_errors", "w_repeat_commands", "w_repeat_errors", "w_edits", "w_rejected_edits",
          "w_same_file_edits", "w_test_runs", "w_failing_tests", "w_views", "w_searches",
          "w_invalid", "w_tests_improved", "w_tests_worse"]
TOTALS = ["n_steps", "n_errors", "n_repeat_commands", "n_repeat_errors", "n_distinct_errors",
          "n_edits", "n_rejected_edits", "max_file_edits", "n_files_edited", "n_files_viewed",
          "n_test_runs", "n_failing_tests", "n_clean_runs"]
NAMES = STREAKS + RECENT + TOTALS
FEATURE_SETS = {"all": NAMES, "window": STREAKS[:4] + RECENT}
COL = {n: i for i, n in enumerate(NAMES)}


class Tracker:
    """Streaming state: feed one step, get one feature row. It cannot see ahead."""

    def __init__(self) -> None:
        self.t = dict.fromkeys(NAMES, 0)
        self.commands: Counter = Counter()
        self.errors: Counter = Counter()
        self.file_edits: Counter = Counter()
        self.viewed: set = set()
        self.window: deque = deque(maxlen=WINDOW)
        self.last_error = ""
        self.last_strict = None
        self.last_failed = -1

    def update(self, s: Step) -> list[int]:
        t = self.t
        repeat_cmd = s.kind != "invalid" and self.commands[s.command] > 0
        repeat_err = bool(s.error) and self.errors[s.error] > 0
        clean_run = s.kind in ("run", "test") and not s.error
        t["n_steps"] += 1

        if s.error:
            t["same_error_streak"] = t["same_error_streak"] + 1 if s.error == self.last_error else 1
            self.last_error = s.error
            t["error_streak"] += 1
            key = (s.command, s.error)
            t["strict_streak"] = t["strict_streak"] + 1 if key == self.last_strict else 1
            self.last_strict = key
        else:
            t["error_streak"] = 0
            t["strict_streak"] = 0
            self.last_strict = None
            if clean_run:
                t["same_error_streak"] = 0
                self.last_error = ""
        t["since_new_command"] = t["since_new_command"] + 1 if repeat_cmd else 0
        t["since_clean_run"] = 0 if clean_run else t["since_clean_run"] + 1

        failing = s.kind == "test" and bool(s.error)
        rejected = s.kind == "edit" and bool(s.error)
        good_edit = s.kind == "edit" and not s.error
        better = worse = False
        if s.n_failed >= 0:
            if self.last_failed >= 0:
                better, worse = s.n_failed < self.last_failed, s.n_failed > self.last_failed
            self.last_failed = s.n_failed
        same_file = good_edit and self.file_edits[s.file] > 0

        self.commands[s.command] += 1
        if s.error:
            self.errors[s.error] += 1
        if good_edit:
            self.file_edits[s.file] += 1
        if s.kind == "view" and s.file:
            self.viewed.add(s.file)

        t["n_errors"] += bool(s.error)
        t["n_repeat_commands"] += repeat_cmd
        t["n_repeat_errors"] += repeat_err
        t["n_distinct_errors"] = len(self.errors)
        t["n_edits"] += good_edit
        t["n_rejected_edits"] += rejected
        t["max_file_edits"] = max(self.file_edits.values(), default=0)
        t["n_files_edited"] = len(self.file_edits)
        t["n_files_viewed"] = len(self.viewed)
        t["n_test_runs"] += s.kind == "test"
        t["n_failing_tests"] += failing
        t["n_clean_runs"] += clean_run

        self.window.append((bool(s.error), repeat_cmd, repeat_err, good_edit, rejected, same_file,
                            s.kind == "test", failing, s.kind == "view", s.kind == "search",
                            s.kind == "invalid", better, worse))
        for name, col in zip(RECENT, zip(*self.window)):
            t[name] = sum(col)
        return [t[n] for n in NAMES]


def session_features(steps: list[Step]) -> np.ndarray:
    tr = Tracker()
    return np.array([tr.update(s) for s in steps], dtype=np.float32).reshape(-1, len(NAMES))
