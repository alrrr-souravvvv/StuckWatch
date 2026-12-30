"""Session-level evaluation. See docs/PROTOCOL.md for definitions."""
import numpy as np
import pandas as pd

LEAD = 10
LANDMARKS = (10, 20, 30)
FPRS = (0.05, 0.10, 0.20)


def session_maxima(scores: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per session: highest score at any warnable step, and with >= LEAD steps still to come.

    A session is flagged at threshold h exactly when the maximum is >= h, so these two
    numbers are enough to compute false alarms and useful catches at every threshold.
    """
    peak = np.full(len(scores), -np.inf)
    early = np.full(len(scores), -np.inf)
    for i, s in enumerate(scores):
        n = len(s)
        if n > 1:
            peak[i] = s[: n - 1].max()
        if n > LEAD:
            early[i] = s[: n - LEAD].max()
    return peak, early


class Curve:
    """Catch rate as a function of false-alarm rate, with per-session bootstrap weights."""

    def __init__(self, peak, early, solved):
        self.ok, self.bad = np.flatnonzero(solved), np.flatnonzero(~solved)
        self.o_ok = self.ok[np.argsort(-peak[self.ok], kind="stable")]
        self.o_bad = self.bad[np.argsort(-early[self.bad], kind="stable")]
        p, e = peak[self.o_ok], early[self.o_bad]
        self.cuts = np.unique(np.concatenate([p, e]))[::-1]
        self.cuts = self.cuts[np.isfinite(self.cuts)]
        self.i_ok = np.searchsorted(-p, -self.cuts, side="right")
        self.i_bad = np.searchsorted(-e, -self.cuts, side="right")

    def points(self, w):
        a = np.concatenate([[0], np.cumsum(w[self.o_ok])])
        b = np.concatenate([[0], np.cumsum(w[self.o_bad])])
        return (np.concatenate([[0], a[self.i_ok] / a[-1]]),
                np.concatenate([[0], b[self.i_bad] / b[-1]]))

    def catch_at(self, fpr, w):
        """Interpolating between thresholds equals breaking ties at random."""
        x, y = self.points(w)
        last = np.append(np.diff(x) > 0, True)  # highest catch rate at each false-alarm rate
        return np.interp(fpr, x[last], y[last])


def repo_weights(repos: np.ndarray, n_boot: int, seed: int):
    codes, uniq = pd.factorize(repos)
    rng = np.random.default_rng(seed)
    yield np.ones(len(repos))
    for _ in range(n_boot):
        yield np.bincount(rng.integers(len(uniq), size=len(uniq)), minlength=len(uniq))[codes].astype(float)


def summary(draws) -> dict:
    d = np.asarray(draws, dtype=float)
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return {"value": round(float(d[0]), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def matched_comparison(sess, maxima: dict, rule: str, rule_h: float, n_boot: int, seed: int) -> dict:
    solved = sess.solved.to_numpy()
    curves = {k: Curve(p, e, solved) for k, (p, e) in maxima.items()}
    fired = maxima[rule][0] >= rule_h
    draws = {k: {"rule": [], **{f: [] for f in FPRS}} for k in curves}
    rule_fpr = []
    for w in repo_weights(sess.repo.to_numpy(), n_boot, seed):
        f0 = np.average(fired[solved], weights=w[solved])
        rule_fpr.append(f0)
        for k, c in curves.items():
            draws[k]["rule"].append(c.catch_at(f0, w))
            for f in FPRS:
                draws[k][f].append(c.catch_at(f, w))
    out = {"rule_false_alarm_rate": summary(rule_fpr), "catch_at_rule_rate": {}, "catch_at": {},
           "difference_at_rule_rate": {}, "difference_at": {}}
    for k in curves:
        out["catch_at_rule_rate"][k] = summary(draws[k]["rule"])
        out["catch_at"][k] = {str(f): summary(draws[k][f]) for f in FPRS}
    for a, b in [("lr_all", "rule3"), ("lr_all", "clock"), ("lr_window", "rule3"),
                 ("lr_window", "clock"), ("rule3", "clock"), ("lr_all", "lr_all_500")]:
        key = f"{a} - {b}"
        out["difference_at_rule_rate"][key] = summary(
            np.subtract(draws[a]["rule"], draws[b]["rule"]))
        out["difference_at"][key] = {
            str(f): summary(np.subtract(draws[a][f], draws[b][f])) for f in FPRS}
    return out


def pair_counts(sess, value) -> pd.DataFrame:
    """Per (model, issue): pairs, and pairs where the failure outranks the success (ties 0.5)."""
    rows = []
    df = pd.DataFrame({"u": sess.model + "|" + sess.issue, "repo": sess.repo.to_numpy(),
                       "y": ~sess.solved.to_numpy(), "v": value})
    for _, g in df.groupby("u", sort=False):
        f, s = g.v[g.y].to_numpy(), g.v[~g.y].to_numpy()
        if len(f) and len(s):
            d = f[:, None] - s[None, :]
            rows.append((g.repo.iloc[0], d.size, (d > 0).sum() + 0.5 * (d == 0).sum()))
    return pd.DataFrame(rows, columns=["repo", "pairs", "wins"])


def auroc(y, v) -> float:
    r = pd.Series(v).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def landmark_auroc(sess, scores: dict, n_boot: int, seed: int) -> dict:
    out = {}
    for k in LANDMARKS:
        alive = (sess.n_steps > k).to_numpy()
        sub = sess[alive].reset_index(drop=True)
        out[k] = {"sessions": int(alive.sum())}
        for name, ss in scores.items():
            v = np.array([s[:k].max() for s, a in zip(ss, alive) if a])
            pc = pair_counts(sub, v)
            draws = [np.dot(w, pc.wins) / np.dot(w, pc.pairs)
                     for w in repo_weights(pc.repo.to_numpy(), n_boot, seed)]
            out[k][name] = {"pooled": round(auroc(~sub.solved.to_numpy(), v), 4),
                            "within_issue": summary(draws), "mixed_issues": len(pc)}
    return out


def next_edit(sess, streaks: list[np.ndarray], n_boot: int, seed: int, upto: int = 6) -> list[dict]:
    """When an error has repeated n times: does it repeat again, and is the issue still solved?

    Controls are runs of the same issue by the same model, still going at the same step,
    whose streak has not reached n. This removes issue difficulty and time spent.
    """
    out = []
    units = sess.groupby(["model", "issue"], sort=False).indices
    T, solved, repo = sess.n_steps.to_numpy(), sess.solved.to_numpy(), sess.repo.to_numpy()
    for n in range(1, upto + 1):
        first = np.array([int(np.argmax(s[:-1] >= n)) + 1 if len(s) > 1 and (s[:-1] >= n).any() else 0
                          for s in streaks])  # step number, 0 = never
        again = np.array([(s >= n + 1).any() for s in streaks])
        hit = first > 0
        rows = []
        for idx in units.values():
            for i in idx[hit[idx]]:
                t = first[i]
                c = idx[(T[idx] > t) & ((first[idx] == 0) | (first[idx] > t))]
                if len(c):
                    rows.append((repo[i], solved[i], solved[c].mean()))
        m = pd.DataFrame(rows, columns=["repo", "obs", "ctl"])
        row = {"n": n, "sessions": int(hit.sum()), "matched": len(m)}
        if hit.any():
            row |= {"solved": round(float(solved[hit].mean()), 4),
                    "repeats_again": round(float(again[hit].mean()), 4)}
        out.append(row)
        if m.empty:
            continue
        o, c, d = [], [], []
        for w in repo_weights(m.repo.to_numpy(), n_boot, seed):
            o.append(np.average(m.obs, weights=w))
            c.append(np.average(m.ctl, weights=w))
            d.append(o[-1] - c[-1])
        row |= {"matched_solved": summary(o), "control_solved": summary(c), "difference": summary(d)}
    return out


def operating_point(sess, scores: list[np.ndarray], h: float) -> dict:
    """What happens in use at one fixed threshold, including the cost of interrupting."""
    T, solved = sess.n_steps.to_numpy(), sess.solved.to_numpy()
    first = np.array([int(np.argmax(s[:-1] >= h)) + 1 if len(s) > 1 and (s[:-1] >= h).any() else 0
                      for s in scores])
    hit = first > 0
    left = np.where(hit, T - first, 0)
    tp = hit & ~solved & (left >= LEAD)
    return {"threshold": round(float(h), 4),
            "false_alarm_rate": round(float(hit[solved].mean()), 4),
            "catch_rate": round(float(tp.sum() / (~solved).sum()), 4),
            "caught_at_any_time": round(float(hit[~solved].mean()), 4),
            "precision": round(float((hit & ~solved).sum() / max(hit.sum(), 1)), 4),
            "median_first_warning_step": float(np.median(first[hit])) if hit.any() else None,
            "median_steps_left_when_failing": float(np.median(left[hit & ~solved])) if hit.any() else None,
            "failed_steps_avoidable": round(float(left[~solved].sum() / T[~solved].sum()), 4),
            "successful_runs_interrupted": int((hit & solved).sum())}
