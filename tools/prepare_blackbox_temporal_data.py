"""Prepare timestamp-verified EMBER2024 Win64 attacker/victim datasets.

Reads cached raw JSONL ZIPs and read-only source memmaps. Outputs are written
to a staging directory and published only after validation succeeds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone
import zipfile

import numpy as np


FEATURE_DIM = 2568
EPOCH_START = int(datetime(2023, 9, 24, tzinfo=timezone.utc).timestamp())
WEEK_SECONDS = 7 * 24 * 60 * 60
ROLES = {
    "attacker_pool": (1, 20, 0.6),
    "victim_train": (21, 44, 0.5),
    "victim_validation": (45, 52, 1.0),
    "final_test": (53, 64, 1.0),
}
INDEX_DTYPE = np.dtype([
    ("source_split", "S5"), ("source_row", "i8"),
    ("sha256", "S64"), ("first_submission_date", "i8"),
    ("last_analysis_date", "i8"), ("week_number", "i2"),
    ("label", "i4"),
])


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def utc_date(timestamp: int) -> str:
    return datetime.fromtimestamp(int(timestamp), timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def find_archives(cache: Path) -> dict[str, Path]:
    archives = {}
    for path in sorted(cache.iterdir()):
        if not path.is_file() or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            for split in ("train", "test"):
                if names and all(name.endswith(f"_Win64_{split}.jsonl") for name in names):
                    if split in archives:
                        raise ValueError(f"Multiple cached Win64 {split} archives. Select a cache explicitly.")
                    archives[split] = path
    if set(archives) != {"train", "test"}:
        raise FileNotFoundError("Both cached Win64 train and test JSONL ZIPs are required.")
    return archives


def scan_metadata(source: Path, ember_root: Path, cache: Path, staging: Path):
    archives = find_archives(cache)
    extractor_module = load_module(ember_root / "src/thrember/features.py", "temporal_ember_features")
    extractor = extractor_module.PEFeatureExtractor()
    if extractor.dim != FEATURE_DIM:
        raise ValueError(f"Unexpected extractor dimension {extractor.dim}")
    sources = {}
    for split in ("train", "test"):
        y_path = source / f"y_{split}.dat"
        x_path = source / f"X_{split}.dat"
        y = np.memmap(y_path, dtype=np.int32, mode="r")
        expected = len(y) * FEATURE_DIM * np.dtype(np.float32).itemsize
        if x_path.stat().st_size != expected:
            raise ValueError(f"Source feature/label size mismatch for {split}")
        x = np.memmap(x_path, dtype=np.float32, mode="r", shape=(len(y), FEATURE_DIM))
        sources[split] = (x, y)
    nrows = sum(len(y) for _, y in sources.values())
    checkpoint_path = staging / "metadata_scan_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {}
    index = np.lib.format.open_memmap(staging / "all_rows.npy", mode="r+" if checkpoint else "w+", dtype=INDEX_DTYPE, shape=(nrows,))
    weeks = list(checkpoint.get("weeks", []))
    offset = 0
    full_checks = checkpoint.get("full_checks", 0)
    row_checks = checkpoint.get("row_checks", 0)
    members_manifest = list(checkpoint.get("members", []))
    completed = {(member["source_split"], member["member"]): member for member in members_manifest}
    anomalies_path = staging / "timestamp_week_disagreements.jsonl"
    for split in ("train", "test"):
        x, y = sources[split]
        source_row = 0
        with zipfile.ZipFile(archives[split]) as archive:
            for member in sorted(archive.namelist()):
                if (split, member) in completed:
                    count = completed[(split, member)]["rows"]
                    source_row += count
                    offset += count
                    continue
                info = archive.getinfo(member)
                week_start = int(datetime.strptime(member[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
                expected_week = (week_start - EPOCH_START) // WEEK_SECONDS + 1
                counts = {0: 0, 1: 0}
                minimum = None
                maximum = None
                member_hash = hashlib.sha256()
                local_row = 0
                with archive.open(member) as stream:
                    for line in stream:
                        member_hash.update(line)
                        raw = json.loads(line)
                        label = int(raw["label"])
                        timestamp = int(raw["first_submission_date"])
                        week = (timestamp - EPOCH_START) // WEEK_SECONDS + 1
                        sha = raw["sha256"]
                        if raw["file_type"] != "Win64" or label not in (0, 1):
                            raise ValueError(f"Invalid type or label in {member}:{local_row + 1}")
                        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                            raise ValueError("Invalid SHA-256 identifier")
                        if int(raw["week_id"]) + 1 != expected_week:
                            raise ValueError(f"Raw week_id and archive week disagree in {member}:{local_row + 1}")
                        if week != expected_week:
                            with anomalies_path.open("a", encoding="utf-8") as anomaly_stream:
                                anomaly_stream.write(json.dumps({
                                    "source_split": split, "source_row": source_row,
                                    "sha256": sha, "member": member,
                                    "archive_week": expected_week,
                                    "submission_week": week,
                                    "first_submission_date": timestamp,
                                    "first_submission_utc": utc_date(timestamp),
                                    "resolution": "Use actual first_submission_date for partition assignment.",
                                }) + "\n")
                        if source_row >= len(y) or y[source_row] != label:
                            raise ValueError(f"Label alignment failed at {split}:{source_row}")

                        # Check 593 numeric feature values on every source row.
                        checks = (
                            (0, 7, extractor.features[0], "general"),
                            (7, 263, extractor.features[1], "histogram"),
                            (263, 519, extractor.features[2], "byteentropy"),
                            (696, 770, extractor.features[4], "header"),
                        )
                        for start, stop, feature, key in checks:
                            expected_values = feature.process_raw_features(raw[key])
                            if not np.array_equal(expected_values, x[source_row, start:stop], equal_nan=True):
                                raise ValueError(f"Feature alignment failed at {split}:{source_row}, group {key}")
                        row_checks += 1
                        # Full 2,568-feature checks at fixed intervals in each weekly member.
                        if local_row % 1250 == 0:
                            expected_vector = extractor.process_raw_features(raw)
                            if not np.array_equal(expected_vector, x[source_row], equal_nan=True):
                                raise ValueError(f"Full-vector alignment failed at {split}:{source_row}")
                            full_checks += 1

                        index[offset] = (split.encode(), source_row, sha.encode(), timestamp,
                                         int(raw["last_analysis_date"]), week, label)
                        counts[label] += 1
                        minimum = timestamp if minimum is None else min(minimum, timestamp)
                        maximum = timestamp if maximum is None else max(maximum, timestamp)
                        source_row += 1
                        offset += 1
                        local_row += 1
                members_manifest.append({"source_split": split, "member": member,
                                         "uncompressed_sha256": member_hash.hexdigest(),
                                         "zip_crc32": info.CRC, "rows": local_row})
                weeks.append({"week_number": expected_week, "source_split": split,
                              "raw_member": member, "rows": local_row,
                              "benign": counts[0], "malware": counts[1],
                              "first_submission_min": utc_date(minimum),
                              "first_submission_max": utc_date(maximum)})
                index.flush()
                write_json(checkpoint_path, {"weeks": weeks, "members": members_manifest,
                                            "row_checks": row_checks, "full_checks": full_checks,
                                            "recovery": checkpoint.get("recovery")})
                print(f"Verified week {expected_week:02d}/64: {local_row:,} rows", flush=True)
        if source_row != len(y):
            raise ValueError(f"Archive row count differs from source memmap for {split}")
    if offset != nrows or {w["week_number"] for w in weeks} != set(range(1, 65)):
        raise ValueError("Incomplete metadata coverage")
    index.flush()
    report = {
        "source_rows": nrows, "labels_checked": row_checks,
        "numeric_features_checked_per_source_row": 593,
        "full_vector_checks": full_checks, "full_vector_dimensions": FEATURE_DIM,
        "raw_archives": {split: file_identity(path) for split, path in archives.items()},
        "source_dat_files": [file_identity(source / f"{kind}_{split}.dat") for split in sources for kind in ("X", "y")],
        "raw_members": members_manifest,
        "interrupted_scan_recovery": checkpoint.get("recovery"),
        "timestamp_week_disagreements": sum(1 for _ in anomalies_path.open()) if anomalies_path.exists() else 0,
        "extractor_source_sha256": hashlib.sha256((ember_root / "src/thrember/features.py").read_bytes()).hexdigest(),
    }
    write_json(staging / "alignment_validation.json", report)
    return index, sources, weeks


def reuse_verified_metadata(previous: Path, source: Path, staging: Path):
    """Reuse a checksummed index only while recorded source identities match."""
    expected = {}
    for line in (previous / "checksums.sha256").read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        expected[relative] = digest
    names = ["all_rows.npy", "alignment_validation.json", "metadata_scan_checkpoint.json",
             "timestamp_week_disagreements.jsonl"]
    for name in names:
        path = previous / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Previous metadata checksum mismatch: {name}")
    report = json.loads((previous / "alignment_validation.json").read_text())
    for identity in report["source_dat_files"] + list(report["raw_archives"].values()):
        if file_identity(Path(identity["path"])) != identity:
            raise ValueError(f"Source identity changed: {identity['path']}")
    for name in names:
        shutil.copy2(previous / name, staging / name)
    index = np.load(staging / "all_rows.npy", mmap_mode="r", allow_pickle=False)
    if index.dtype != INDEX_DTYPE or len(index) != report["source_rows"]:
        raise ValueError("Reused metadata shape/dtype mismatch")
    sources = {}
    for split in ("train", "test"):
        y = np.memmap(source / f"y_{split}.dat", dtype=np.int32, mode="r")
        x = np.memmap(source / f"X_{split}.dat", dtype=np.float32, mode="r", shape=(len(y), FEATURE_DIM))
        split_rows = index[index["source_split"] == split.encode()]
        if not np.array_equal(split_rows["source_row"], np.arange(len(y))) or not np.array_equal(split_rows["label"], y):
            raise ValueError(f"Reused source mapping mismatch: {split}")
        sources[split] = (x, y)
    checkpoint = json.loads((staging / "metadata_scan_checkpoint.json").read_text())
    write_json(staging / "metadata_reuse.json", {
        "previous_artifact": str(previous.resolve()),
        "all_rows_sha256": expected["all_rows.npy"],
        "source_identity_checks": "size and mtime match prior alignment report",
        "raw_feature_alignment": "inherited from prior verified scan; not rerun",
        "label_alignment": "all source rows rechecked",
    })
    print("Reused checksummed metadata; source identities and all labels verified", flush=True)
    return index, sources, checkpoint["weeks"]


def stratified_sample(index, eligible, fraction, seed):
    selected = []
    for week in np.unique(index["week_number"][eligible]):
        for label in (0, 1):
            group = eligible[(index["week_number"][eligible] == week) & (index["label"][eligible] == label)]
            count = int(round(len(group) * fraction))
            if len(group) and count == 0:
                raise ValueError("A week/class stratum is too small for the requested fraction")
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(week), label]))
            selected.append(rng.choice(group, size=count, replace=False))
    rows = np.concatenate(selected).astype(np.int64)
    ordering = np.lexsort((index["sha256"][rows], index["first_submission_date"][rows]))
    return rows[ordering]


def metadata_rows(index, rows):
    for position, row_id in enumerate(rows):
        row = index[row_id]
        yield [position, int(row_id), row["source_split"].decode(), int(row["source_row"]),
               row["sha256"].decode(), int(row["first_submission_date"]),
               utc_date(row["first_submission_date"]), int(row["last_analysis_date"]),
               int(row["week_number"]), int(row["label"])]


METADATA_COLUMNS = ["partition_row", "global_source_row", "source_split", "source_row", "sha256",
                    "first_submission_date", "first_submission_utc", "last_analysis_date",
                    "week_number", "label"]


def write_partition(name, index, rows, sources, staging, feature_names):
    directory = staging / name
    directory.mkdir()
    np.save(directory / "global_source_rows.npy", rows, allow_pickle=False)
    with (directory / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(METADATA_COLUMNS)
        writer.writerows(metadata_rows(index, rows))
    x_out = np.memmap(directory / "X.dat", dtype=np.float32, mode="w+", shape=(len(rows), FEATURE_DIM))
    y_out = np.memmap(directory / "y.dat", dtype=np.int32, mode="w+", shape=(len(rows),))
    nonfinite = 0
    for start in range(0, len(rows), 2048):
        stop = min(start + 2048, len(rows))
        chunk_rows = rows[start:stop]
        source_split = index["source_split"][chunk_rows]
        for split, (x, _) in sources.items():
            local = np.flatnonzero(source_split == split.encode())
            if local.size:
                x_out[start + local] = x[index["source_row"][chunk_rows[local]]]
        y_out[start:stop] = index["label"][chunk_rows]
        nonfinite += int(np.count_nonzero(~np.isfinite(x_out[start:stop])))
    x_out.flush()
    y_out.flush()
    # Read back every copied cell in bounded chunks.
    x_check = np.memmap(directory / "X.dat", dtype=np.float32, mode="r", shape=x_out.shape)
    for start in range(0, len(rows), 2048):
        stop = min(start + 2048, len(rows))
        chunk_rows = rows[start:stop]
        for split, (x, _) in sources.items():
            local = np.flatnonzero(index["source_split"][chunk_rows] == split.encode())
            if local.size and not np.array_equal(x_check[start + local], x[index["source_row"][chunk_rows[local]]], equal_nan=True):
                raise ValueError(f"Copied feature validation failed in {name}")
    if not np.array_equal(y_out, index["label"][rows]):
        raise ValueError(f"Copied label validation failed in {name}")
    if nonfinite:
        raise ValueError(f"Found {nonfinite} nonfinite feature values in {name}")

    # Small readable feature preview, with all columns named in a separate dictionary.
    preview_names = ["size", "timestamp", "major_image_version", "minor_image_version",
                     "major_linker_version", "minor_linker_version", "num_write_sections"]
    columns = [feature_names.index(value) for value in preview_names]
    preview_rows = np.unique(np.linspace(0, len(rows) - 1, 12, dtype=int))
    with (directory / "feature_preview.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(METADATA_COLUMNS + preview_names)
        for position in preview_rows:
            metadata = next(metadata_rows(index, rows[position:position + 1]))
            metadata[0] = int(position)
            writer.writerow(metadata + [float(x_check[position, col]) for col in columns])
    summary = {
        "partition": name, "rows": len(rows), "features": FEATURE_DIM,
        "benign": int(np.sum(y_out == 0)), "malware": int(np.sum(y_out == 1)),
        "first_submission_min": utc_date(index["first_submission_date"][rows].min()),
        "first_submission_max": utc_date(index["first_submission_date"][rows].max()),
        "week_min": int(index["week_number"][rows].min()),
        "week_max": int(index["week_number"][rows].max()),
        "feature_dtype": "float32", "label_dtype": "int32", "storage_order": "C",
        "row_order": "first_submission_date ascending, then SHA-256",
        "copied_features_checked": int(len(rows) * FEATURE_DIM),
        "nonfinite_feature_values": nonfinite,
    }
    write_json(directory / "partition.json", summary)
    print(f"Materialized {name}: {len(rows):,} rows", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ember-root", type=Path, default=Path("/Users/falcon/Machine Learning/ember2024/EMBER2024"))
    parser.add_argument("--defense-repo", type=Path, default=Path(__file__).resolve().parents[2] / "Defense GMM-Maha", help="Shared feature-name helper repository.")
    parser.add_argument("--cache", type=Path, default=Path("/Users/falcon/.cache/huggingface/hub/datasets--joyce8--EMBER2024/blobs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/blackbox_temporal_win64_seed2026"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true", help="Resume a staging directory with verified metadata checkpoints.")
    parser.add_argument("--reuse-metadata-from", type=Path, help="Reuse a checksummed prior scan after source identity and label checks.")
    args = parser.parse_args()
    output = args.output.resolve()
    staging = output.with_name(output.name + ".building")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if staging.exists() and not args.resume:
        raise FileExistsError(f"An unfinished staging directory exists: {staging}")
    if shutil.disk_usage(output.parent).free < 8 * 1024 ** 3:
        raise RuntimeError("At least 8 GiB of free space is required")
    staging.mkdir(parents=True, exist_ok=args.resume)
    source = args.ember_root / "data/Win64"
    if args.reuse_metadata_from:
        index, sources, weeks = reuse_verified_metadata(args.reuse_metadata_from, source, staging)
    else:
        index, sources, weeks = scan_metadata(source, args.ember_root, args.cache, staging)

    # Dataset identities are deduplicated before sampling. Conflicting labels stop preparation.
    order = np.lexsort((index["first_submission_date"], index["sha256"]))
    same = index["sha256"][order[1:]] == index["sha256"][order[:-1]]
    duplicates = order[1:][same]
    if np.any(index["label"][order[1:][same]] != index["label"][order[:-1][same]]):
        raise ValueError("Duplicate SHA-256 identities have conflicting labels")
    eligible_mask = np.ones(len(index), dtype=bool)
    eligible_mask[duplicates] = False
    with (staging / "excluded_duplicates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(METADATA_COLUMNS)
        writer.writerows(metadata_rows(index, duplicates))

    helper = load_module(args.defense_repo / "src/features/ember2024_feature_utils.py", "temporal_feature_names")
    feature_names = helper.build_feature_names()
    assert len(feature_names) == FEATURE_DIM and len(set(feature_names)) == FEATURE_DIM
    with (staging / "feature_names.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["feature_id", "feature_name"])
        writer.writerows(enumerate(feature_names))

    partitions = {}
    summaries = []
    all_selected = set()
    for name, (first, last, fraction) in ROLES.items():
        eligible = np.flatnonzero(eligible_mask & (index["week_number"] >= first) & (index["week_number"] <= last))
        rows = stratified_sample(index, eligible, fraction, args.seed)
        if all_selected.intersection(map(int, rows)):
            raise ValueError("Partition source rows overlap")
        all_selected.update(map(int, rows))
        partitions[name] = rows
        summary = write_partition(name, index, rows, sources, staging, feature_names)
        summary.update({"eligible_pool_rows": len(eligible), "sampling_fraction": fraction})
        summaries.append(summary)
    selected_hashes = index["sha256"][np.array(sorted(all_selected), dtype=np.int64)]
    if len(np.unique(selected_hashes)) != len(selected_hashes):
        raise ValueError("Partition SHA-256 identities overlap")
    for left, right in zip(ROLES, list(ROLES)[1:]):
        if index["first_submission_date"][partitions[left]].max() >= index["first_submission_date"][partitions[right]].min():
            raise ValueError("Partition chronology is invalid")

    folds = []
    folds_dir = staging / "victim_forward_folds"
    folds_dir.mkdir()
    victim_weeks = index["week_number"][partitions["victim_train"]]
    for number, train_last, val_first, val_last in [(1, 32, 33, 36), (2, 36, 37, 40), (3, 40, 41, 44)]:
        fit = np.flatnonzero(victim_weeks <= train_last)
        val = np.flatnonzero((victim_weeks >= val_first) & (victim_weeks <= val_last))
        assert fit.size and val.size and not np.intersect1d(fit, val).size
        np.save(folds_dir / f"fold_{number}_train_rows.npy", fit, allow_pickle=False)
        np.save(folds_dir / f"fold_{number}_validation_rows.npy", val, allow_pickle=False)
        folds.append({"fold": number, "train_week_first": 21, "train_week_last": train_last,
                      "validation_week_first": val_first, "validation_week_last": val_last,
                      "train_rows": len(fit), "validation_rows": len(val),
                      "index_coordinates": "local rows in victim_train/X.dat"})

    with (staging / "weekly_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(weeks[0]) + list(ROLES)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for week in weeks:
            writer.writerow({**week, **{name: int(np.sum(index["week_number"][rows] == week["week_number"])) for name, rows in partitions.items()}})
    with (staging / "partition_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    write_json(staging / "manifest.json", {
        "status": "complete", "seed": args.seed,
        "timestamp_field": "first_submission_date", "timezone": "UTC",
        "week_number_convention": "1-based; original raw week_id is 0-based",
        "sampling": "60 percent attacker and 50 percent victim training independently within each week/class stratum; full validation and future test",
        "partitions": summaries, "victim_forward_folds": folds,
        "excluded_duplicate_source_rows": int(len(duplicates)),
        "source_rows": len(index), "selected_rows": len(all_selected),
        "partition_row_overlap": 0, "partition_sha256_overlap": 0,
        "copied_feature_validation": "all copied cells checked against read-only source memmaps",
        "source_alignment_validation": "593 raw-derived numeric features and label on every source row; full vectors at fixed 1,250-row intervals in every weekly archive member",
        "label_time_caveat": "Historical submission dates with supplied retrospective labels; historical label availability was not reconstructed.",
        "attacker_pool_scope": "Attacker-owned pool only. Reserve disjoint fitting, development/probe, and benign-carrier subsets before training or attack selection.",
        "preparation_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    (staging / "README.md").write_text(
        "# EMBER2024 Win64 temporal attacker/victim data\n\n"
        "Prepared with seed 2026. `partition_summary.csv` gives actual counts and dates.\n\n"
        "- `attacker_pool` covers weeks 1-20 at 60% per week/class.\n"
        "- `victim_train` covers weeks 21-44 at 50% per week/class.\n"
        "- `victim_validation` covers weeks 45-52 with all eligible rows.\n"
        "- `final_test` covers weeks 53-64 with all eligible future rows.\n\n"
        "Each directory contains `X.dat` (float32, rows by 2568), `y.dat` (int32), "
        "`metadata.csv`, `global_source_rows.npy`, a small named-feature preview, and `partition.json`. "
        "Rows are ordered by first submission time and SHA-256. `feature_names.csv` maps every numeric column.\n\n"
        "```python\nimport json\nfrom pathlib import Path\nimport numpy as np\n\n"
        "p = Path('artifacts/blackbox_temporal_win64_seed2026/attacker_pool')\n"
        "info = json.loads((p / 'partition.json').read_text())\n"
        "X = np.memmap(p / 'X.dat', dtype='float32', mode='r', shape=(info['rows'], info['features']))\n"
        "y = np.memmap(p / 'y.dat', dtype='int32', mode='r')\nprint(X[0, :10], y[0])\n```\n\n"
        "`all_rows.npy` maps the entire original Win64 corpus to hashes and metadata. "
        "`alignment_validation.json` records row-alignment checks and raw-member hashes. "
        "`excluded_duplicates.csv` records later duplicate identities excluded before sampling. "
        "Victim forward-fold index files refer to local rows in `victim_train`.\n\n"
        "The `timestamp` feature shown in previews is the PE/COFF header timestamp. "
        "Chronological splits use the separate `first_submission_date` metadata. "
        "The first-submission date is an observation date. Supplied labels may reflect later analyses.\n\n"
        "The attacker pool still needs a disjoint fitting/development/carrier allocation before experiments. "
        "No source/victim model was trained during preparation. The existing queryattack CLI does not yet consume "
        "these four ownership-specific datasets automatically.\n",
        encoding="utf-8",
    )
    # Mark the alignment/selection stage complete only after publication succeeds.
    os.replace(staging, output)
    print(f"COMPLETE: {output}", flush=True)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
