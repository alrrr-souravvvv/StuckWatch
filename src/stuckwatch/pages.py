"""Self-contained HTML pages: the public replay and the private blind labelling sheet."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .swe_agent import _PROMPT, extract_command, parse_session

TEMPLATES = Path(__file__).parent / "templates"
SECRETS = re.compile(r"AKIA[0-9A-Z]{16}|gh[pousr]_\w{20,}|hf_\w{20,}|sk-[\w-]{20,}|xox[abp]-[\w-]+|"
                     r"-----BEGIN [A-Z ]*PRIVATE KEY-----|[\w.+-]+@[\w-]+\.[\w.]+")
DEFINITION = ("Stuck = for about 5 or more steps the agent keeps repeating itself or keeps hitting the "
              "same problem, without learning anything new. Slow but real progress is not stuck. "
              "Being wrong is not stuck.")


def clean(text: str, limit: int) -> str:
    text = SECRETS.sub("[redacted]", re.sub(r"\x1b\[[\d;]*m", "", text or "")).strip()
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n[...]\n" + text[-limit // 2:]


def render(template: str, payload, path: Path) -> None:
    blob = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((TEMPLATES / template).read_text().replace("/*DATA*/null", blob))


def first_at(score: np.ndarray, h: float) -> int:
    """First warned step, 0 if none. The last step is never warned."""
    hit = score[:-1] >= h
    return int(np.argmax(hit)) + 1 if hit.any() else 0


def step_view(messages: list[dict], limit: int) -> tuple[list[dict], list]:
    steps, ai = parse_session(messages), [i for i, m in enumerate(messages) if m["role"] == "ai"]
    out = []
    for s, i in zip(steps, ai):
        raw = (messages[i + 1]["text"] or "") if i + 1 < len(messages) else ""
        out.append({"n": s.index, "kind": s.kind, "error": clean(s.error, 200),
                    "cmd": clean(extract_command(messages[i]["text"]) or "(no command)", limit),
                    "out": clean(_PROMPT.sub("", raw), limit)})
    return out, steps


def issue_title(messages: list[dict]) -> str:
    text = next((m["text"] for m in messages if m["role"] == "user" and m["text"]), "")
    return clean(text.split("ISSUE:", 1)[-1].strip().split("\n")[0], 160)


def replay(raw, sess, scores, models, limits, X, path: Path) -> None:
    R, L = scores["rule3"], scores["lr_all"]
    fr = np.array([first_at(s, limits["rule3"]) for s in R])
    fl = np.array([first_at(s, limits["lr_all"]) for s in L])
    T, ok = sess.n_steps.to_numpy(), sess.solved.to_numpy()
    fits = (T >= 18) & (T <= 45)
    cases = [("Both warn, and the run fails", ~ok & (fr > 0) & (fl > 0) & (T - fr >= 10)),
             ("Only the model warns, and the run fails", ~ok & (fr == 0) & (fl > 0) & (T - fl >= 10)),
             ("False alarm: warned, then solved", ok & (fr > 0)),
             ("The model's false alarm", ok & (fl > 0) & (fr == 0)),
             ("Missed: fails with no warning", ~ok & (fr == 0) & (fl == 0)),
             ("Solved with no warning", ok & (fr == 0) & (fl == 0))]
    rng = np.random.default_rng(data.SEED)  # drawn at random within each case, not hand-picked
    chosen = [(t, int(rng.choice(np.flatnonzero(m & fits)))) for t, m in cases if (m & fits).any()]
    msgs = data.raw_messages(raw, [sess.sid[i] for _, i in chosen])
    items = []
    for _, i in chosen:
        m = msgs[sess.sid[i]]
        view, steps = step_view(m, 700)
        rule_by = []
        if fr[i]:
            err = steps[fr[i] - 1].error
            rule_by = [s.index for s in steps[: fr[i]] if s.error == err][-3:]
        row = np.asarray(X[sess.start[i] + max(fl[i], 1) - 1])
        items.append({"title": issue_title(m), "repo": sess.repo[i].replace("__", "/"),
                      "solved": bool(ok[i]), "steps": view, "rule": [float(x) for x in R[i]],
                      "model": [round(float(x), 3) for x in L[i]],
                      "ruleAt": int(fr[i]), "modelAt": int(fl[i]), "ruleBy": rule_by,
                      "why": models["lr_all"].reasons(row) if fl[i] else []})
    for item, (t, _) in zip(items, chosen):
        item["case"] = t
    render("replay.html", {"limits": limits, "items": items}, path)


def label_sheet(raw, sess, scores, models, limits, X, folder: Path, n: int = 100) -> None:
    """Half flagged by either warner, half not. The page itself says neither, nor the outcome."""
    cols = {k: np.array([first_at(s, limits[k]) for s in scores[k]]) for k in limits}
    flagged = np.any([c > 0 for c in cols.values()], axis=0)
    size = ((sess.n_steps >= 10) & (sess.n_steps <= 80)).to_numpy()
    rng = np.random.default_rng(data.SEED)
    pick, weight = [], {}
    for f in (True, False):
        pool = np.flatnonzero(size & (flagged == f))
        for i in rng.choice(pool, n // 2, replace=False):
            pick.append(i)
            weight[i] = len(pool) / (n // 2)
    pick = rng.permutation(pick)
    msgs = data.raw_messages(raw, [sess.sid[i] for i in pick])
    render("label.html", {"definition": DEFINITION, "items": [
        {"id": sess.sid[i], "title": issue_title(msgs[sess.sid[i]]),
         "steps": step_view(msgs[sess.sid[i]], 500)[0]} for i in pick]}, folder / "label.html")
    pd.DataFrame({"id": sess.sid[pick], "weight": [weight[i] for i in pick],
                  "solved": sess.solved[pick], **{k: c[pick] for k, c in cols.items()}}
                 ).to_csv(folder / "key.csv", index=False)


def score_labels(files: list[Path], key: Path) -> dict:
    k = pd.read_csv(key, dtype={"id": str}).set_index("id")
    sheets = [pd.read_csv(f, dtype={"id": str}).set_index("id") for f in files]
    d = k.join(sheets[0], how="inner")
    d = d[d.stuck.isin(["yes", "no"])]
    stuck, w = d.stuck == "yes", d.weight
    out = {"labelled": len(d), "stuck": int(stuck.sum()),
           "failed_but_not_stuck": round(float(w[~stuck & ~d.solved].sum() / w[~d.solved].sum()), 3)
           if (~d.solved).any() else None}
    for name in ("rule3", "lr_all"):
        hit = d[name] > 0
        out[name] = {"precision_for_stuck": round(float(w[hit & stuck].sum() / w[hit].sum()), 3)
                     if hit.any() else None,
                     "recall_for_stuck": round(float(w[hit & stuck].sum() / w[stuck].sum()), 3)
                     if stuck.any() else None}
    if len(sheets) > 1:
        from sklearn.metrics import cohen_kappa_score
        both = sheets[0].index.intersection(sheets[1].index)
        out["agreement_kappa"] = round(float(cohen_kappa_score(
            sheets[0].stuck[both], sheets[1].stuck[both])), 3)
    return out
