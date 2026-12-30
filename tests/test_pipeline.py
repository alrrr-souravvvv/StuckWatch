import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from stuckwatch import data, pages


def session(issue, solved, n):
    msgs = [{"role": "system", "text": None}, {"role": "user", "text": "ISSUE:\nBroken thing\n"}]
    for _ in range(n):
        msgs += [{"role": "ai", "text": "Try.\n```\npython a.py\n```"},
                 {"role": "user", "text": "ValueError: x\n(Open file: n/a)\n(Current directory: /r)\nbash-$"}]
    return {"instance_id": issue, "model_name": "m", "target": solved, "exit_status": "submitted",
            "trajectory": msgs}


def test_build_load_and_raw_lookup(tmp_path):
    rows = [session("a__b-1", True, 3), session("a__b-1", True, 3), session("c__d-2", False, 5)]
    for i, f in enumerate(data.FILES):
        pq.write_table(pa.Table.from_pylist(rows if i == 0 else [session(f"e__f-{i}", False, 2)]),
                       tmp_path / f)
    stats = data.build(tmp_path, tmp_path / "out", workers=2)
    s, X = data.load(tmp_path / "out")
    assert stats["duplicate_sessions_dropped"] == 1 and len(s) == 13
    c = s[s.issue == "c__d-2"].iloc[0]
    assert X[c.start: c.start + c.n_steps, 0].tolist() == [1, 2, 3, 4, 5]
    assert len(data.raw_messages(tmp_path, [c.sid])[c.sid]) == 12


def test_pages_escape_and_redact(tmp_path):
    pages.render("replay.html", {"x": "</script><b>"}, tmp_path / "p.html")
    assert "</script><b>" not in (tmp_path / "p.html").read_text()
    assert "[redacted]" in pages.clean("mail me@site.org now", 100)


def test_score_labels(tmp_path):
    pd.DataFrame({"id": ["0-1", "0-2", "0-3"], "weight": [1, 1, 2], "solved": [False, False, True],
                  "rule3": [4, 0, 5], "lr_all": [3, 2, 0]}).to_csv(tmp_path / "key.csv")
    (tmp_path / "l.csv").write_text("id,stuck,from_step\n0-1,yes,3\n0-2,no,\n0-3,no,\n")
    r = pages.score_labels([tmp_path / "l.csv", tmp_path / "l.csv"], tmp_path / "key.csv")
    assert r["rule3"] == {"precision_for_stuck": 0.333, "recall_for_stuck": 1.0}
    assert r["lr_all"]["precision_for_stuck"] == 0.5 and r["agreement_kappa"] == 1.0
    json.dumps(r)
