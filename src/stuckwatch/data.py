"""Download, verify, split and parse. Labels are kept in a separate table from features."""
import hashlib
import json
import logging
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .features import NAMES, session_features
from .swe_agent import parse_session

log = logging.getLogger("stuckwatch")
DATASET = "nebius/SWE-agent-trajectories"
REVISION = "68195a1450865274106246d0d0296a1d6807b88e"
FILES = [f"train-{i:05d}-of-00012.parquet" for i in range(12)]
SEED = 20261230


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(raw: Path, manifest: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    known = json.loads(manifest.read_text())["files"] if manifest.exists() else {}
    seen = {}
    for name in FILES:
        path = raw / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{name}"
            log.info("downloading %s", name)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
        seen[name] = sha256(path)
        if name in known and known[name] != seen[name]:
            raise SystemExit(f"{name}: hash differs from {manifest}; delete it and retry")
    if not manifest.exists():
        manifest.write_text(json.dumps(
            {"dataset": DATASET, "revision": REVISION, "licence": "CC-BY-4.0", "files": seen}, indent=2))


def repo_of(instance_id: str) -> str:
    return instance_id.rsplit("-", 1)[0].lower()


def split_of(repo: str) -> str:
    bucket = int(hashlib.sha256(repo.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 60 else "val" if bucket < 80 else "test"


def _parse_file(path: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    meta, feats = [], []
    stats = {"sessions": 0, "no_steps": 0, "steps": 0, "invalid_steps": 0, "error_steps": 0}
    row = 0
    cols = ["instance_id", "model_name", "target", "exit_status", "trajectory"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200, columns=cols):
        for r in batch.to_pylist():
            sid = f"{path.name[6:11]}-{row}"
            row += 1
            stats["sessions"] += 1
            steps = parse_session(r["trajectory"])  # receives messages only, never the label
            if not steps:
                stats["no_steps"] += 1
                continue
            stats["steps"] += len(steps)
            stats["invalid_steps"] += sum(s.kind == "invalid" for s in steps)
            stats["error_steps"] += sum(bool(s.error) for s in steps)
            digest = hashlib.sha1("\x00".join(
                m["text"] or "" for m in r["trajectory"]).encode("utf-8", "replace")).hexdigest()
            repo = repo_of(r["instance_id"])
            meta.append((sid, r["instance_id"], repo, split_of(repo), r["model_name"],
                         bool(r["target"]), r["exit_status"], len(steps), digest))
            feats.append(session_features(steps))
    df = pd.DataFrame(meta, columns=["sid", "issue", "repo", "split", "model", "solved",
                                     "exit_status", "n_steps", "digest"])
    return df, np.concatenate(feats), stats


def build(raw: Path, out: Path, workers: int = 8) -> dict:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_parse_file, [raw / f for f in FILES]))
    sessions = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.concatenate([p[1] for p in parts])
    ends = sessions.n_steps.cumsum().to_numpy()
    sessions["start"] = ends - sessions.n_steps.to_numpy()
    sessions["duplicate"] = sessions.duplicated(["issue", "digest"])
    stats = {k: sum(p[2][k] for p in parts) for k in parts[0][2]}
    stats["duplicate_sessions_dropped"] = int(sessions.duplicate.sum())
    stats["seconds"] = round(time.time() - t0, 1)
    np.save(out / "features.npy", X)
    sessions.to_parquet(out / "sessions.parquet")
    (out / "stats.json").write_text(json.dumps({**stats, "features": NAMES}, indent=2))
    log.info("parse stats: %s", stats)
    return stats


def load(out: Path) -> tuple[pd.DataFrame, np.ndarray]:
    s = pd.read_parquet(out / "sessions.parquet")
    return s[~s.duplicate].reset_index(drop=True), np.load(out / "features.npy", mmap_mode="r")


def dev_sample(sessions: pd.DataFrame, n: int = 500) -> pd.DataFrame:
    return sessions[sessions.split == "train"].sample(n, random_state=SEED)


def raw_messages(raw: Path, sids: list[str]) -> dict[str, list[dict]]:
    """Messages for a few sessions, for replay and labelling. The outcome is not returned."""
    want: dict[str, set[int]] = {}
    for sid in sids:
        f, r = sid.split("-")
        want.setdefault(f, set()).add(int(r))
    out = {}
    for f, rows in want.items():
        base = 0
        path = raw / f"train-{f}-of-00012.parquet"
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200, columns=["trajectory"]):
            for r in [r for r in rows if base <= r < base + len(batch)]:
                out[f"{f}-{r}"] = batch["trajectory"][r - base].as_py()
            base += len(batch)
    return out
