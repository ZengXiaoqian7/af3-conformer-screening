#!/usr/bin/env python3
"""Generate or verify the SHA-256 cryptographic lineage manifest linking frozen
numerical inputs, git-ignored binary caches, structural CIFs, figure scripts,
and the finalized manuscript figure deliverables (Fig 1-6 + Fig S1).

Usage:
  # Write/update manifest (only when intentionally freezing figure deliverables)
  python3 conformation_screening/scripts/figures_manuscript/generate_manifest_sha256.py --write

  # Verify ALL entries (frozen inputs + ignored caches + CIFs + scripts + figures)
  python3 conformation_screening/scripts/figures_manuscript/generate_manifest_sha256.py --verify

  # Verify frozen numerical inputs & caches only (read-only pre-flight check)
  python3 conformation_screening/scripts/figures_manuscript/generate_manifest_sha256.py --verify-inputs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CS_ROOT = SCRIPT_DIR.parents[1]
REPO_ROOT = CS_ROOT.parent
FIG_DIR = CS_ROOT / "results" / "budget_screening" / "figures_manuscript"
MANIFEST_PATH = FIG_DIR / "frozen_inputs_and_figures_sha256.json"

LOCAL_OPTIONAL_GROUPS = {"ignored_binary_caches", "structural_cif_inputs"}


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


def git_rev(ref: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", ref],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def collect_group_paths() -> Dict[str, List[Path]]:
    # 1. Frozen tracked numerical inputs (configs + results tables + homology audit)
    frozen_tracked: List[Path] = []
    for p in sorted((CS_ROOT / "configs").glob("*")):
        if p.is_file() and p.name != "environment-figures.yml":
            frozen_tracked.append(p)
    ladder_csv = CS_ROOT / "results" / "tables" / "05_ranking_ladder_summary.csv"
    if ladder_csv.is_file():
        frozen_tracked.append(ladder_csv)
    for sub in ("tables", "homology"):
        d = CS_ROOT / "results" / "budget_screening" / sub
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and not p.name.startswith("."):
                    frozen_tracked.append(p)

    # 2. Git-ignored binary caches (.npz, .pkl) used to produce frozen tables
    ignored_caches: List[Path] = []
    for d in (
        CS_ROOT / "results" / "cache",
        CS_ROOT / "results" / "budget_screening" / "oof",
    ):
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and not p.name.startswith("."):
                    ignored_caches.append(p)

    # 3. Structural CIF inputs for PyMOL 3D panels
    cif_inputs: List[Path] = []
    for p in (
        CS_ROOT / "data_external" / "2WFA.cif",
        CS_ROOT / "data_external" / "2WF5.cif",
        REPO_ROOT / "results" / "pymol" / "extracted_structures" / "seed-139_sample-2.cif",
        REPO_ROOT / "results" / "pymol" / "extracted_structures" / "seed-115_sample-3.cif",
    ):
        if p.is_file():
            cif_inputs.append(p)

    # 4. Figure generation scripts & Conda environment lockfile
    figure_scripts: List[Path] = []
    env_yml = CS_ROOT / "configs" / "environment-figures.yml"
    if env_yml.is_file():
        figure_scripts.append(env_yml)
    for p in sorted(SCRIPT_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts:
            figure_scripts.append(p)

    # 5. Finalized manuscript figure deliverables (21 PDF/SVG/PNG + captions + PyMOL assets)
    manuscript_figures: List[Path] = []
    for p in sorted(FIG_DIR.rglob("*")):
        if (
            p.is_file()
            and not p.name.startswith(".")
            and p.resolve() != MANIFEST_PATH.resolve()
        ):
            manuscript_figures.append(p)

    return {
        "frozen_tracked_inputs": sorted(set(frozen_tracked), key=rel_posix),
        "ignored_binary_caches": sorted(set(ignored_caches), key=rel_posix),
        "structural_cif_inputs": sorted(set(cif_inputs), key=rel_posix),
        "figure_scripts": sorted(set(figure_scripts), key=rel_posix),
        "manuscript_figures": sorted(set(manuscript_figures), key=rel_posix),
    }


def build_manifest() -> dict:
    groups = collect_group_paths()
    serialized: Dict[str, Dict[str, dict]] = {}
    counts: Dict[str, int] = {}
    for gname, paths in groups.items():
        entries: Dict[str, dict] = {}
        for p in paths:
            digest, size = sha256_file(p)
            entries[rel_posix(p)] = {"sha256": digest, "bytes": size}
        serialized[gname] = entries
        counts[gname] = len(entries)

    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_numerical_freeze_tag": "v0.1-numerical-freeze",
        "git_numerical_freeze_commit": git_rev("v0.1-numerical-freeze^{commit}"),
        "file_counts": counts,
        "groups": serialized,
    }


def verify_manifest(groups_to_check: List[str], allow_missing_local: bool) -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: manifest not found: {MANIFEST_PATH}", file=sys.stderr)
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    current_paths = collect_group_paths()
    mismatches: List[str] = []
    skipped_local = 0
    verified = 0

    for gname in groups_to_check:
        expected_map = manifest["groups"].get(gname, {})
        for rel, meta in expected_map.items():
            full = REPO_ROOT / rel
            if not full.is_file():
                if allow_missing_local and gname in LOCAL_OPTIONAL_GROUPS:
                    skipped_local += 1
                    continue
                mismatches.append(f"MISSING [{gname}] {rel}")
                continue
            digest, size = sha256_file(full)
            if digest != meta["sha256"] or size != meta["bytes"]:
                mismatches.append(
                    f"CHANGED [{gname}] {rel} "
                    f"(expected {meta['sha256'][:12]} / {meta['bytes']}B, "
                    f"got {digest[:12]} / {size}B)"
                )
            else:
                verified += 1

        # Detect unexpected extra files in strictly controlled groups
        if gname in {"frozen_tracked_inputs", "manuscript_figures"}:
            actual_rels = {rel_posix(p) for p in current_paths.get(gname, [])}
            extras = sorted(actual_rels - set(expected_map.keys()))
            for ex in extras:
                mismatches.append(f"UNEXPECTED_EXTRA [{gname}] {ex}")

    if mismatches:
        print(f"SHA-256 VERIFICATION FAILED ({len(mismatches)} issue(s)):", file=sys.stderr)
        for m in mismatches:
            print(f"  - {m}", file=sys.stderr)
        return 1

    extra_note = f", skipped {skipped_local} optional local files" if skipped_local else ""
    print(f"SHA-256 VERIFICATION PASSED: {verified} files match manifest ({', '.join(groups_to_check)}{extra_note}).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Compute and write SHA-256 manifest JSON.")
    mode.add_argument("--verify", action="store_true", help="Verify all 5 groups against manifest.")
    mode.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Verify frozen inputs, ignored caches, and CIFs only.",
    )
    ap.add_argument(
        "--allow-missing-local",
        action="store_true",
        help="Allow missing git-ignored binary caches or local CIFs when verifying in a clean clone.",
    )
    args = ap.parse_args()

    if args.write:
        manifest = build_manifest()
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote SHA-256 manifest: {MANIFEST_PATH}")
        for gname, cnt in manifest["file_counts"].items():
            print(f"  - {gname}: {cnt} files")
        return 0

    if args.verify_inputs:
        return verify_manifest(
            ["frozen_tracked_inputs", "ignored_binary_caches", "structural_cif_inputs"],
            allow_missing_local=args.allow_missing_local,
        )

    return verify_manifest(
        [
            "frozen_tracked_inputs",
            "ignored_binary_caches",
            "structural_cif_inputs",
            "figure_scripts",
            "manuscript_figures",
        ],
        allow_missing_local=args.allow_missing_local,
    )


if __name__ == "__main__":
    raise SystemExit(main())
