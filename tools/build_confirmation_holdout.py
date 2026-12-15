"""Build a disjoint confirmation holdout from unused EMBER2024 Win64 rows.

Uses only unique eligible rows from weeks 21-44 that were not selected into
attacker_pool, victim_train, victim_validation, or final_test. It materializes
feature vectors from the read-only source memmaps and records provenance.
"""
from __future__ import annotations
import csv, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ART = Path(__file__).resolve().parents[1] / "artifacts/blackbox_temporal_win64_seed2026"
OUT = Path(__file__).resolve().parents[1] / "artifacts/confirmation_holdout_unused_weeks21_44_seed2026"
DIM = 2568
ROLES = ("attacker_pool", "victim_train", "victim_validation", "final_test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if OUT.exists() or OUT.with_name(OUT.name + ".building").exists():
        raise FileExistsError(f"Output or staging directory already exists: {OUT}")
    report = json.loads((ART / "alignment_validation.json").read_text())
    for item in report["source_dat_files"]:
        p = Path(item["path"])
        st = p.stat()
        if not p.is_file() or st.st_size != item["bytes"] or st.st_mtime_ns != item["mtime_ns"]:
            raise RuntimeError(f"Source identity changed since alignment validation: {p}")
    idx = np.load(ART / "all_rows.npy", mmap_mode="r", allow_pickle=False)
    selected = set()
    selected_hashes = set()
    for role in ROLES:
        ids = np.load(ART / role / "global_source_rows.npy", mmap_mode="r", allow_pickle=False)
        selected.update(map(int, ids))
        selected_hashes.update(bytes(x).decode() for x in idx[ids]["sha256"])
    duplicate_ids = set()
    with (ART / "excluded_duplicates.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            duplicate_ids.add(int(row["global_source_row"]))
    eligible = np.flatnonzero((idx["week_number"] >= 21) & (idx["week_number"] <= 44))
    rows = np.array([i for i in eligible if int(i) not in selected and int(i) not in duplicate_ids], dtype=np.int64)
    rows = rows[np.lexsort((idx["sha256"][rows], idx["first_submission_date"][rows]))]
    labels = idx["label"][rows]
    counts = {str(c): int(np.sum(labels == c)) for c in (0, 1)}
    if len(rows) != 120000 or counts != {"0": 60000, "1": 60000}:
        raise RuntimeError(f"Unexpected holdout coverage: {len(rows)} rows, labels={counts}")
    hashes = [bytes(v).decode() for v in idx[rows]["sha256"]]
    if len(set(hashes)) != len(rows) or set(hashes).intersection(selected_hashes):
        raise RuntimeError("Duplicate or selected SHA-256 identity found in holdout")
    staging = OUT.with_name(OUT.name + ".building")
    staging.mkdir(parents=True)
    np.save(staging / "global_source_rows.npy", rows, allow_pickle=False)
    fields = ["partition_row", "global_source_row", "source_split", "source_row", "sha256", "first_submission_date", "first_submission_utc", "last_analysis_date", "week_number", "label"]
    with (staging / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(fields)
        for pos, g in enumerate(rows):
            r = idx[g]
            dt = datetime.fromtimestamp(int(r["first_submission_date"]), timezone.utc).isoformat()
            w.writerow([pos, int(g), bytes(r["source_split"]).decode(), int(r["source_row"]), bytes(r["sha256"]).decode(), int(r["first_submission_date"]), dt, int(r["last_analysis_date"]), int(r["week_number"]), int(r["label"])])
    x_path = staging / "X.dat"; y_path = staging / "y.dat"
    X = np.memmap(x_path, dtype="float32", mode="w+", shape=(len(rows), DIM))
    y = np.memmap(y_path, dtype="int32", mode="w+", shape=(len(rows),))
    source = {}
    for split in ("train", "test"):
        yp = Path(report["source_dat_files"][0]["path"]).parent / f"y_{split}.dat"
        xp = yp.with_name(f"X_{split}.dat")
        sy = np.memmap(yp, dtype="int32", mode="r")
        source[split] = (np.memmap(xp, dtype="float32", mode="r", shape=(len(sy), DIM)), sy)
    for start in range(0, len(rows), 2048):
        stop = min(start + 2048, len(rows)); rr = rows[start:stop]
        for split, (sx, _) in source.items():
            mask = idx[rr]["source_split"] == split.encode()
            local = np.flatnonzero(mask)
            if local.size:
                X[start + local] = sx[idx[rr[local]]["source_row"]]
        y[start:stop] = labels[start:stop]
        if not np.isfinite(X[start:stop]).all():
            raise RuntimeError(f"Non-finite feature at output rows {start}:{stop}")
    X.flush(); y.flush()
    summary = {
        "status": "complete", "partition": "confirmation_holdout_unused_weeks21_44",
        "rows": len(rows), "features": DIM, "benign": counts["0"], "malware": counts["1"],
        "week_min": int(idx[rows]["week_number"].min()), "week_max": int(idx[rows]["week_number"].max()),
        "first_submission_min_utc": datetime.fromtimestamp(int(idx[rows]["first_submission_date"].min()), timezone.utc).isoformat(),
        "first_submission_max_utc": datetime.fromtimestamp(int(idx[rows]["first_submission_date"].max()), timezone.utc).isoformat(),
        "source_partition_overlap_rows": 0, "source_partition_sha256_overlap": 0,
        "selected_from": "unique eligible rows not sampled into any of the four existing partitions",
        "role": "independent sample-level confirmation holdout; same weeks as victim training, so not a forward-time test",
        "source_manifest": str((ART / "manifest.json").resolve()),
        "source_manifest_sha256": sha256(ART / "manifest.json"),
        "source_alignment_report_sha256": sha256(ART / "alignment_validation.json"),
    }
    (staging / "partition.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (staging / "README.md").write_text(
        "# Independent confirmation holdout\n\n"
        "This set contains 120,000 unique eligible EMBER2024 Win64 rows (60,000 benign, 60,000 malware) from weeks 21-44. It uses the unused complement of the original stratified 50% victim-training sample. It is disjoint by source row and SHA-256 from all four published partitions.\n\n"
        "Use only for final evaluation of the already frozen clean, matched-control, and poisoned models across the existing seeds and poison rates. Do not use it to train models, set thresholds, select triggers/carriers, or choose settings.\n\n"
        "Because these samples are from the same weeks as victim training, this is an independent sample-level holdout, not a later-time/forward-chaining test. The existing weeks 53-64 test remains the chronological future test and its prior pilot reuse should be disclosed. Historical labels may be retrospective.\n",
        encoding="utf-8")
    checks = []
    for p in sorted(staging.iterdir()):
        if p.is_file(): checks.append(f"{sha256(p)}  {p.name}")
    (staging / "checksums.sha256").write_text("\n".join(checks) + "\n", encoding="utf-8")
    os.replace(staging, OUT)
    print(json.dumps(summary, indent=2))
    print(f"OUTPUT={OUT}")
    print(f"CHECKSUMS={len(checks)}")

if __name__ == "__main__":
    main()
