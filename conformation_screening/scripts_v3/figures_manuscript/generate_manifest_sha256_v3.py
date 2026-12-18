#!/usr/bin/env python3
"""Generate or verify the SHA-256 cryptographic manifest for the v3 refactored
numerical tables, scripts, PyMOL assets, and 6-figure manuscript suite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CS_ROOT = SCRIPT_DIR.parents[1]
REPO_ROOT = CS_ROOT.parent
V3_TBL_DIR = CS_ROOT / "results" / "refactored_v3" / "tables"
FIG_DIR = CS_ROOT / "results" / "refactored_v3" / "figures_manuscript"
MANIFEST_PATH = FIG_DIR / "v3_inputs_and_figures_sha256.json"


def sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def collect_groups() -> Dict[str, List[Path]]:
    v3_tables = sorted(
        p for p in V3_TBL_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")
    )
    frozen_aux = [
        p
        for p in (
            CS_ROOT / "results" / "tables" / "14_p71447_exp_vs_pred_comparison.csv",
            CS_ROOT / "results" / "tables" / "14_extra_states_group_H_and_pairs.csv",
            CS_ROOT / "results" / "budget_screening" / "tables" / "structural_case_and_zip_audit.json",
            CS_ROOT / "results" / "budget_screening" / "tables" / "nested_geometry_lr_summary.csv",
        )
        if p.is_file()
    ]
    v3_scripts = sorted(
        p
        for p in (CS_ROOT / "scripts_v3").rglob("*")
        if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts
    )
    v3_figures = sorted(
        p
        for p in FIG_DIR.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.resolve() != MANIFEST_PATH.resolve()
    )
    return {
        "v3_numerical_tables": v3_tables,
        "frozen_auxiliary_inputs": frozen_aux,
        "v3_scripts": v3_scripts,
        "v3_manuscript_figures": v3_figures,
    }


def write_manifest() -> None:
    groups = collect_groups()
    serialized: Dict[str, Dict[str, dict]] = {}
    counts: Dict[str, int] = {}
    for gname, paths in groups.items():
        entries: Dict[str, dict] = {}
        for p in paths:
            digest, size = sha256_file(p)
            entries[rel_posix(p)] = {"sha256": digest, "bytes": size}
        serialized[gname] = entries
        counts[gname] = len(entries)
    payload = {
        "schema_version": 1,
        "suite": "refactored_v3",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_counts": counts,
        "groups": serialized,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote SHA-256 manifest: {MANIFEST_PATH}")
    for gname, cnt in counts.items():
        print(f"  - {gname}: {cnt} files")


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: manifest not found: {MANIFEST_PATH}", file=sys.stderr)
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    current = collect_groups()
    mismatches: List[str] = []
    verified = 0
    for gname, expected in manifest["groups"].items():
        for rel, meta in expected.items():
            full = REPO_ROOT / rel
            if not full.is_file():
                mismatches.append(f"MISSING [{gname}] {rel}")
                continue
            digest, size = sha256_file(full)
            if digest != meta["sha256"] or size != meta["bytes"]:
                mismatches.append(f"CHANGED [{gname}] {rel}")
            else:
                verified += 1
        actual_rels = {rel_posix(p) for p in current.get(gname, [])}
        for ex in sorted(actual_rels - set(expected.keys())):
            mismatches.append(f"UNEXPECTED_EXTRA [{gname}] {ex}")
    if mismatches:
        print(f"SHA-256 VERIFICATION FAILED ({len(mismatches)} issue(s)):", file=sys.stderr)
        for m in mismatches:
            print(f"  - {m}", file=sys.stderr)
        return 1
    print(f"SHA-256 VERIFICATION PASSED: {verified} files match manifest cleanly.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.write:
        write_manifest()
        return 0
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
