"""Audit the canonical 3% Person 2-only whitebox artifact set."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXACT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_exact_seed2026"
ASR_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_hardbenign_multiseed_2026_2030"
DETECT_ROOT = ROOT / "artifacts" / "whitebox_person2_hardbenign_detectability_fixed_v2_2026_2030"
MULTIRATE_ASR_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_hardbenign_multirate_2026_2030"
MULTIRATE_DETECT_ROOT = ROOT / "artifacts" / "whitebox_person2_hardbenign_detectability_multirate_2026_2030"
DEFAULT_OUTPUT = ROOT / "artifacts" / "whitebox_person2_final_settings_audit_3pct_2026_2030.json"
SELECTORS = ["corr_count_abs_shap", "count_abs_shap", "min_population", "quantile_95"]
SEEDS = [2026, 2027, 2028, 2029, 2030]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> dict:
    manifest_path = root / "checksums_manifest.json"
    expected = read_json(manifest_path)
    missing = []
    mismatched = []
    for relative, expected_hash in expected.items():
        path = root / relative
        if not path.is_file():
            missing.append(relative)
        elif sha256(path) != expected_hash:
            mismatched.append(relative)
    return {
        "entries": len(expected),
        "missing": missing,
        "mismatched": mismatched,
        "passed": not missing and not mismatched,
    }


def git_state() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True
        ).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "commit": commit, "working_tree_status": status}


def run(output_path: Path) -> dict:
    exact = read_json(EXACT_ROOT / "run_manifest.json")
    asr = read_json(ASR_ROOT / "run_manifest.json")
    detect = read_json(DETECT_ROOT / "run_manifest.json")
    multirate_asr = read_json(MULTIRATE_ASR_ROOT / "run_manifest.json")
    multirate_detect = read_json(MULTIRATE_DETECT_ROOT / "run_manifest.json")
    checksums = {
        "exact_seed2026": verify_manifest(EXACT_ROOT),
        "hardbenign_multiseed": verify_manifest(ASR_ROOT),
        "detectability_fixed_v2": verify_manifest(DETECT_ROOT),
        "hardbenign_multirate": verify_manifest(MULTIRATE_ASR_ROOT),
        "detectability_multirate": verify_manifest(MULTIRATE_DETECT_ROOT),
    }

    checks = {
        "exact_complete": exact.get("status") == "complete",
        "exact_person2_only": exact.get("transferability_run") is False,
        "exact_no_final_test": exact.get("final_test_used") is False,
        "exact_feature_count": exact.get("feature_count") == 2568,
        "exact_trigger_feature_count": exact.get("trigger_feature_count") == 19,
        "exact_selectors": exact.get("selectors") == SELECTORS,
        "exact_hardbenign_rate_present": (
            (EXACT_ROOT / "hard_benign" / "rate_03pct").is_dir()
        ),
        "asr_complete": asr.get("status") == "complete",
        "asr_hardbenign_only": asr.get("sampling_strategy") == "hard_benign",
        "asr_rate": asr.get("rate_percent") == 3.0,
        "asr_seeds": asr.get("seeds") == SEEDS,
        "asr_selectors": asr.get("selectors") == SELECTORS,
        "asr_trigger_and_carrier_frozen": asr.get("trigger_and_carrier_frozen") is True,
        "asr_person2_only": asr.get("transferability_run") is False,
        "asr_no_final_test": asr.get("final_test_used") is False,
        "detect_complete": detect.get("status") == "complete",
        "detect_hardbenign_only": detect.get("sampling_strategy") == "hard_benign",
        "detect_rate": detect.get("rate_percent") == 3.0,
        "detect_seeds": detect.get("seeds") == SEEDS,
        "detect_selectors": detect.get("selectors") == SELECTORS,
        "detect_top_k": detect.get("top_k") == 32,
        "detect_person2_only": detect.get("transferability_run") is False,
        "detect_no_final_test": detect.get("final_test_used") is False,
        "multirate_asr_complete": multirate_asr.get("status") == "complete",
        "multirate_asr_hardbenign_only": multirate_asr.get("sampling_strategy") == "hard_benign",
        "multirate_asr_rates": multirate_asr.get("rates_percent") == [5.0, 7.0, 10.0],
        "multirate_asr_seeds": multirate_asr.get("seeds") == SEEDS,
        "multirate_asr_selectors": multirate_asr.get("selectors") == SELECTORS,
        "multirate_asr_person2_only": multirate_asr.get("transferability_run") is False,
        "multirate_asr_no_final_test": multirate_asr.get("final_test_used") is False,
        "multirate_asr_per_seed_rows": sum(1 for _ in (MULTIRATE_ASR_ROOT / "per_seed_results.csv").open(encoding="utf-8")) == 61,
        "multirate_detect_complete": multirate_detect.get("status") == "complete",
        "multirate_detect_hardbenign_only": multirate_detect.get("sampling_strategy") == "hard_benign",
        "multirate_detect_rates": multirate_detect.get("rates_percent") == [5.0, 7.0, 10.0],
        "multirate_detect_seeds": multirate_detect.get("seeds") == SEEDS,
        "multirate_detect_selectors": multirate_detect.get("selectors") == SELECTORS,
        "multirate_detect_methods": multirate_detect.get("methods") == ["hdbscan", "isolation_forest", "spectral_signature"],
        "multirate_detect_top_k": multirate_detect.get("top_k") == 32,
        "multirate_detect_person2_only": multirate_detect.get("transferability_run") is False,
        "multirate_detect_no_final_test": multirate_detect.get("final_test_used") is False,
        "multirate_detect_rows": sum(1 for _ in (MULTIRATE_DETECT_ROOT / "per_seed_detectability.csv").open(encoding="utf-8")) == 181,
        "all_selector_triggers_have_19_pairs": all(
            len(read_json(EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json")["feature_value_pairs"])
            == 19
            for selector in SELECTORS
        ),
        "all_checksums_pass": all(item["passed"] for item in checksums.values()),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "canonical 3%, 5%, 7%, and 10% Person 2-only hard-benign whitebox settings",
        "scripts": {
            "exact": {"path": "tools/run_whitebox_person2_exact.py", "sha256": sha256(ROOT / "tools/run_whitebox_person2_exact.py")},
            "multiseed": {"path": "tools/run_whitebox_person2_hardbenign_multiseed.py", "sha256": sha256(ROOT / "tools/run_whitebox_person2_hardbenign_multiseed.py")},
            "detectability": {"path": "tools/run_whitebox_person2_hardbenign_detectability.py", "sha256": sha256(ROOT / "tools/run_whitebox_person2_hardbenign_detectability.py")},
            "multirate_asr": {"path": "tools/run_whitebox_person2_hardbenign_multirate.py", "sha256": sha256(ROOT / "tools/run_whitebox_person2_hardbenign_multirate.py")},
            "multirate_detectability": {"path": "tools/run_whitebox_person2_hardbenign_detectability_multirate.py", "sha256": sha256(ROOT / "tools/run_whitebox_person2_hardbenign_detectability_multirate.py")},
            "audit": {"path": "tools/audit_whitebox_final_settings.py", "sha256": sha256(Path(__file__))},
        },
        "git": git_state(),
        "checks": checks,
        "checksum_verification": checksums,
        "remaining_scope": {
            "rates_not_yet_audited": [],
            "forward_time_evaluation": "not included",
            "additional_paper_selectors": "not included",
            "transferability": "not included",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
