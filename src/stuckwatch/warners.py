"""Warning scores. Each takes a feature matrix and returns one score per step."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .features import COL, FEATURE_SETS

RULES = {"rule3": "same_error_streak", "strict3": "strict_streak", "clock": "n_steps"}
RULE_THRESHOLD = 3


@dataclass
class LogReg:
    """Stored as plain JSON, so loading a model never runs code."""

    names: list
    mean: list
    std: list
    coef: list
    intercept: float

    def _z(self, X: np.ndarray) -> np.ndarray:
        cols = [COL[n] for n in self.names]
        return (np.log1p(X[:, cols]) - np.array(self.mean)) / np.array(self.std)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self._z(X) @ np.array(self.coef) + self.intercept

    def reasons(self, row: np.ndarray, top: int = 4) -> list[dict]:
        """Counts that are above average and raise the score, strongest first.

        Overlapping counts get weights of opposite sign, so a low count can also raise the
        score. Those are left out: they are real arithmetic but poor explanations.
        """
        z = self._z(row.reshape(1, -1))[0]
        coef = np.array(self.coef)
        order = [i for i in np.argsort(-z * coef) if z[i] > 0 and coef[i] > 0][:top]
        return [{"feature": self.names[i], "value": int(row[COL[self.names[i]]]),
                 "push": round(float(z[i] * coef[i]), 2)} for i in order]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "LogReg":
        return cls(**json.loads(path.read_text()))


def step_rows(sessions, last_excluded: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of each session's steps, and which session each belongs to."""
    lengths = sessions.n_steps.to_numpy() - int(last_excluded)
    owner = np.repeat(np.arange(len(sessions)), lengths)
    offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return sessions.start.to_numpy()[owner] + offset, owner


def fit(sessions, X: np.ndarray, feature_set: str) -> LogReg:
    names = FEATURE_SETS[feature_set]
    rows, owner = step_rows(sessions)
    y = ~sessions.solved.to_numpy()[owner]
    w = 1.0 / np.bincount(owner, minlength=len(sessions))[owner]  # each session counts once
    for cls in (True, False):
        w[y == cls] *= 0.5 / w[y == cls].sum()
    w *= len(sessions)
    Z = np.log1p(np.asarray(X[np.sort(rows)])[:, [COL[n] for n in names]][np.argsort(np.argsort(rows))])
    mean, std = Z.mean(0), Z.std(0)
    std[std == 0] = 1
    lr = LogisticRegression(alpha=1.0, max_iter=1000).fit((Z - mean) / std, y, sample_weight=w)
    return LogReg(names, mean.tolist(), std.tolist(), lr.coef_[0].tolist(), float(lr.intercept_[0]))


def score(name: str, X: np.ndarray, models: dict) -> np.ndarray:
    if name in RULES:
        return np.asarray(X[:, COL[RULES[name]]], dtype=float)
    return models[name].score(np.asarray(X))
