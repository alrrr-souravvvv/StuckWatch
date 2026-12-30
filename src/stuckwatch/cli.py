"""Command line. Run `stuckwatch all` to reproduce every number."""
import argparse
import hashlib
import json
import logging
import platform
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import data, evaluate, pages, warners

log = logging.getLogger("stuckwatch")
RAW, OUT, RES = Path("data/raw"), Path("data/processed"), Path("results")
MANIFEST, PROTOCOL = Path("data_manifest.json"), Path("docs/PROTOCOL.md")
LEARNED = {"lr_all": "all", "lr_window": "window", "lr_all_500": "all"}


def provenance(t0: float) -> dict:
    src = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        src.update(p.read_bytes())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"dataset_revision": data.REVISION, "manifest_sha256": data.sha256(MANIFEST),
            "protocol_sha256": data.sha256(PROTOCOL), "source_sha256": src.hexdigest(),
            "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
            "packages": {p: version(p) for p in ("numpy", "pandas", "pyarrow", "scikit-learn")},
            "seed": data.SEED, "seconds": round(time.time() - t0, 1),
            "peak_memory_gb": round(rss / (1e9 if sys.platform == "darwin" else 1e6), 2),
            "api_cost_usd": 0}


def load_models() -> dict:
    return {k: warners.LogReg.load(RES / f"model_{k}.json") for k in LEARNED}


def train() -> None:
    s, X = data.load(OUT)
    RES.mkdir(exist_ok=True)
    for name, fs in LEARNED.items():
        sub = data.dev_sample(s) if name.endswith("500") else s[s.split == "train"]
        t = time.time()
        warners.fit(sub.sort_values("start"), X, fs).save(RES / f"model_{name}.json")
        log.info("trained %s on %d sessions in %.1fs", name, len(sub), time.time() - t)


def split_scores(s, X, split: str, models: dict):
    sess = s[s.split == split].sort_values("start").reset_index(drop=True)
    rows, _ = warners.step_rows(sess, last_excluded=False)
    F = np.asarray(X[rows])
    cuts = np.cumsum(sess.n_steps.to_numpy())[:-1]
    names = list(warners.RULES) + list(models)
    return sess, {n: np.split(warners.score(n, F, models), cuts) for n in names}


def context(split: str):
    """Sessions, scores, models and deployed thresholds, for the pages."""
    s, X = data.load(OUT)
    models = load_models()
    sess, scores = split_scores(s, X, split, models)
    deployed = json.loads((RES / "test.json").read_text())["deployed"]
    limits = {k: deployed[k]["threshold"] for k in ("rule3", "lr_all")}
    return sess, scores, models, limits, X


def run_eval(split: str, n_boot: int) -> dict:
    t0 = time.time()
    s, X = data.load(OUT)
    models = load_models()
    sess, scores = split_scores(s, X, split, models)
    maxima = {k: evaluate.session_maxima(v) for k, v in scores.items()}
    res = {"split": split, "sessions": len(sess), "repos": int(sess.repo.nunique()),
           "issues": int(sess.issue.nunique()), "failure_rate": round(float((~sess.solved).mean()), 4),
           "largest_repo_share": round(float(sess.repo.value_counts(normalize=True).iloc[0]), 4)}
    res["matched"] = evaluate.matched_comparison(sess, maxima, "rule3", warners.RULE_THRESHOLD,
                                                 n_boot, data.SEED)
    res["landmark_auroc"] = evaluate.landmark_auroc(sess, scores, n_boot, data.SEED)
    res["next_edit"] = evaluate.next_edit(sess, scores["rule3"], n_boot, data.SEED)

    val, vs = split_scores(s, X, "val", models)
    ok = val.solved.to_numpy()
    vm = {k: evaluate.session_maxima(v)[0][ok] for k, v in vs.items()}
    rule_fpr = float((vm["rule3"] >= warners.RULE_THRESHOLD).mean())
    res["deployed"] = {"note": "thresholds chosen on validation repositories only"}
    for k in scores:
        if k in ("rule3", "strict3"):
            h = warners.RULE_THRESHOLD
        else:  # smallest threshold whose validation false-alarm rate does not exceed the rule's
            h = np.nextafter(np.quantile(vm[k], 1 - rule_fpr, method="higher"), np.inf)
        res["deployed"][k] = evaluate.operating_point(sess, scores[k], h)
    big = sess.repo.value_counts().index[0]  # post hoc, see protocol deviations
    keep = (sess.repo != big).to_numpy()
    r = evaluate.matched_comparison(sess[keep].reset_index(drop=True),
                                    {k: (p[keep], e[keep]) for k, (p, e) in maxima.items()},
                                    "rule3", warners.RULE_THRESHOLD, n_boot, data.SEED)
    res["without_largest_repo"] = {"dropped": big, "sessions": int(keep.sum()), **{
        k: r[k] for k in ("rule_false_alarm_rate", "catch_at_rule_rate", "difference_at_rule_rate")}}
    res["by_model"] = {}
    for m, g in sess.groupby("model"):
        i = g.index.to_numpy()
        if g.solved.sum() < 30:
            res["by_model"][m] = {"sessions": len(g), "note": "under 30 successes, not scored"}
            continue
        sub = {k: (p[i], e[i]) for k, (p, e) in maxima.items()}
        r = evaluate.matched_comparison(g.reset_index(drop=True), sub, "rule3",
                                        warners.RULE_THRESHOLD, 200, data.SEED)
        res["by_model"][m] = {"sessions": len(g), "successes": int(g.solved.sum()),
                              "rule_false_alarm_rate": r["rule_false_alarm_rate"],
                              "catch_at_rule_rate": r["catch_at_rule_rate"]}
    res["provenance"] = provenance(t0)
    path = RES / f"{split}.json"
    path.write_text(json.dumps(res, indent=2, default=float))
    log.info("wrote %s", path)
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(prog="stuckwatch", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("download", "parse", "train"):
        sub.add_parser(c)
    a = sub.add_parser("all", help="download, parse, train, evaluate")
    e = sub.add_parser("evaluate")
    e.add_argument("split", choices=["val", "test"])
    for p in (a, e):
        p.add_argument("--boot", type=int, default=1000)
    sub.add_parser("replay", help="write docs/index.html")
    sub.add_parser("label-sheet", help="write labels/label.html, a blind labelling page")
    q = sub.add_parser("score-labels", help="compare your exported labels with the warners")
    q.add_argument("csv", nargs="+", type=Path)
    args = ap.parse_args()
    if args.cmd in ("download", "all"):
        data.download(RAW, MANIFEST)
    if args.cmd in ("parse", "all"):
        data.build(RAW, OUT)
    if args.cmd in ("train", "all"):
        train()
    if args.cmd == "all":
        for sp in ("val", "test"):
            run_eval(sp, args.boot)
    if args.cmd in ("replay", "all"):
        pages.replay(RAW, *context("val"), Path("docs/index.html"))
    if args.cmd == "label-sheet":
        pages.label_sheet(RAW, *context("test"), Path("labels"))
    if args.cmd == "score-labels":
        print(json.dumps(pages.score_labels(args.csv, Path("labels/key.csv")), indent=2))
    if args.cmd == "evaluate":
        run_eval(args.split, args.boot)


if __name__ == "__main__":
    main()
