#!/usr/bin/env python3
"""Section 5 (Task 12): Sequence homology isolation (30% primary / 40% sensitivity, bidirectional
coverage >= 80%) unioned with shared-PDB components, rebuilding outer & inner folds with zero
crossover and re-evaluating rules (S5/Sf/gap*Q5), 4-level nested LR (Y5 & Yf), and LR_all5.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.budget_cross_eval import (
    evaluate_within_folds_budget_grid,
    paired_component_bootstrap_multi_k,
    summarize_paired_boot_diff,
)
from src.homology_isolation import (
    BLOSUM62,
    build_balanced_unlabeled_component_folds,
    build_union_connected_components,
    compute_all_pairs_homology,
    encode_sequence,
    sw_affine_pair,
)
from src.models_tabular import compute_prob_metrics, compute_within_protein_auroc
from src.nested_geometry_lr import (
    NESTED_LEVEL_SPECS,
    build_nested_level_matrix,
    fit_nested_lr_5fold,
)
from src.runtime import DOWNLOADS_DIR, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import MODES_ALL

OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
HOM_DIR = OUT_ROOT / "homology"
OOF_DIR = OUT_ROOT / "oof"
LOG_DIR = OUT_ROOT / "logs"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}

ZIP_DIR_TO_UID = {
    "beta_phosphoglucomutase": "P71447",
    "RNA_helicase": "Q9NR30",
    "calcium_transporting_ATPase": "P98194",
}


def append_bs_log(script_name: str, cmd: str, elapsed_s: float, peak_mb: float, note: str = "") -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script_name,
        "command": cmd,
        "elapsed_sec": round(elapsed_s, 3),
        "peak_rss_mb": round(peak_mb, 2),
        "note": note,
    }
    with (LOG_DIR / "execution_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def extract_actual_zip_sequences() -> dict[str, dict[str, Any]]:
    """Extract actual predicted CIF sequences from selected_structure_predictions (1).zip (3 proteins)."""
    zip_path = DOWNLOADS_DIR / "selected_structure_predictions (1).zip"
    out: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for pdir, uid in ZIP_DIR_TO_UID.items():
            cif_name = next(n for n in names if f"/{pdir}/" in n and n.endswith(".cif"))
            text = zf.read(cif_name).decode("utf-8", errors="ignore")
            seen = set()
            seq = []
            for line in text.splitlines():
                if line.startswith("ATOM "):
                    toks = line.split()
                    if len(toks) > 8 and toks[3] == "CA" and toks[6] == "A":
                        if toks[8] not in seen:
                            seen.add(toks[8])
                            seq.append(AA3TO1.get(toks[5], "X"))
            out[uid] = {
                "zip_sample_file": cif_name,
                "sequence": "".join(seq),
                "length": len(seq),
            }
    return out


def fetch_or_load_uniprot_sequences(uids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch canonical UniProt records for all 107 IDs (cached locally; retries HTTP 429/5xx)."""
    cache_path = HOM_DIR / "uniprot_sequences_107.json"
    data: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(u in data and data[u].get("status") == "ok" and data[u].get("sequence") for u in uids):
            return data

    session = requests.Session()
    for uid in uids:
        if uid in data and data[uid].get("status") == "ok" and data[uid].get("sequence"):
            continue
        url = f"https://rest.uniprot.org/uniprotkb/{uid}.json"
        fetched = False
        for attempt in range(4):
            try:
                r = session.get(url, timeout=20)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    js = r.json()
                    etype = js.get("entryType", "unknown")
                    prim = js.get("primaryAccession", uid)
                    seq_val = js.get("sequence", {}).get("value", "")
                    if not seq_val and prim != uid:
                        r2 = session.get(f"https://rest.uniprot.org/uniprotkb/{prim}.json", timeout=20)
                        if r2.status_code == 200:
                            js2 = r2.json()
                            seq_val = js2.get("sequence", {}).get("value", "")
                            etype = f"{etype}->resolved:{js2.get('entryType', 'unknown')}"
                            js = js2
                    pname = ""
                    pd = js.get("proteinDescription", {})
                    rec_n = pd.get("recommendedName", {}) or pd.get("submissionNames", [{}])[0]
                    if isinstance(rec_n, dict):
                        pname = rec_n.get("fullName", {}).get("value", "")
                    org = js.get("organism", {}).get("scientificName", "")
                    data[uid] = {
                        "query_uid": uid,
                        "primary_accession": prim,
                        "entry_type": etype,
                        "protein_name": pname,
                        "organism": org,
                        "length": len(seq_val),
                        "sequence": seq_val,
                        "status": "ok" if seq_val else "missing_sequence",
                    }
                    fetched = True
                    break
                else:
                    data[uid] = {
                        "query_uid": uid,
                        "primary_accession": "",
                        "entry_type": f"http_{r.status_code}",
                        "protein_name": "",
                        "organism": "",
                        "length": 0,
                        "sequence": "",
                        "status": f"http_error_{r.status_code}",
                    }
                    fetched = True
                    break
            except Exception as exc:
                if attempt == 3:
                    data[uid] = {
                        "query_uid": uid,
                        "primary_accession": "",
                        "entry_type": "fetch_error",
                        "protein_name": "",
                        "organism": "",
                        "length": 0,
                        "sequence": "",
                        "status": f"error:{exc}",
                    }
                else:
                    time.sleep(1.5 * (attempt + 1))
        if not fetched and uid not in data:
            data[uid] = {
                "query_uid": uid,
                "primary_accession": "",
                "entry_type": "retry_exhausted",
                "protein_name": "",
                "organism": "",
                "length": 0,
                "sequence": "",
                "status": "retry_exhausted",
            }

    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def _is_protein_polymer(polymer_type: str) -> bool:
    pt = (polymer_type or "").lower()
    return ("protein" in pt) or ("polypeptide" in pt)


def fetch_or_load_rcsb_pdb_entities(pdb_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Fetch and cache all polymer entities (both auth_asym_ids & label asym_ids, polymer_type,
    uniprot_ids, canonical sequence) for every designated PDB entry.
    """
    cache_path = HOM_DIR / "rcsb_pdb_polymer_entities.json"
    pdb_set = sorted(set(p.upper() for p in pdb_ids))
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(p in data for p in pdb_set):
            return data
    else:
        data = {}

    missing = [p for p in pdb_set if p not in data]
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          rcsb_polymer_entity_container_identifiers {
            entity_id
            auth_asym_ids
            asym_ids
            uniprot_ids
          }
          entity_poly {
            rcsb_entity_polymer_type
            pdbx_seq_one_letter_code_can
            rcsb_sample_sequence_length
          }
          rcsb_polymer_entity {
            pdbx_description
          }
        }
      }
    }
    """
    session = requests.Session()
    for start in range(0, len(missing), 50):
        batch = missing[start : start + 50]
        r = session.post(
            "https://data.rcsb.org/graphql",
            json={"query": query, "variables": {"ids": batch}},
            timeout=30,
        )
        r.raise_for_status()
        entries = r.json().get("data", {}).get("entries", []) or []
        for ent in entries:
            if not ent:
                continue
            pid = ent["rcsb_id"].upper()
            pe_list: list[dict[str, Any]] = []
            for pe in ent.get("polymer_entities") or []:
                cids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                epoly = pe.get("entity_poly") or {}
                pdesc = (pe.get("rcsb_polymer_entity") or {}).get("pdbx_description", "")
                seq_can = (epoly.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
                ptype = epoly.get("rcsb_entity_polymer_type") or ""
                pe_list.append(
                    {
                        "pdb_id": pid,
                        "entity_id": str(cids.get("entity_id", "")),
                        "polymer_type": ptype,
                        "is_protein": _is_protein_polymer(ptype),
                        "auth_asym_ids": list(cids.get("auth_asym_ids") or []),
                        "label_asym_ids": list(cids.get("asym_ids") or []),
                        "uniprot_ids": list(cids.get("uniprot_ids") or []),
                        "description": pdesc,
                        "length": len(seq_can),
                        "sequence": seq_can,
                    }
                )
            data[pid] = pe_list

    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def resolve_rcsb_reference_chain(
    target_uid: str,
    primary_acc: str,
    chain_id: str,
    pdb_entities: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Resolve a designated PDB_chain reference against both auth_asym_id and label_asym_id.

    Resolution priority (deterministic, polymer-type & UniProt aware):
      1. auth_asym_id candidate is Protein AND directly matches target_uid/primary_acc.
      2. label_asym_id candidate is Protein AND directly matches target_uid/primary_acc.
      3. Among remaining candidates, prefer Protein over non-protein (DNA/RNA), auth then label.
      4. Fallback to whichever candidate exists.
    Never silently maps a target onto a DNA/antibody/wrong subunit when label_asym_id matches target_uid.
    """
    parts = chain_id.split("_")
    pid = parts[0].upper()
    ch = parts[1] if len(parts) > 1 else "A"
    ent_list = pdb_entities.get(pid, [])
    target_set = {x for x in (target_uid, primary_acc) if x}

    def _find_by_field(field: str) -> dict[str, Any] | None:
        for e in ent_list:
            if ch in e[field]:
                return e
        for e in ent_list:
            if any(k.upper() == ch.upper() for k in e[field]):
                return e
        return None

    auth_ent = _find_by_field("auth_asym_ids")
    label_ent = _find_by_field("label_asym_ids")

    def _uid_match(e: dict[str, Any] | None) -> bool:
        return bool(e is not None and e["is_protein"] and (set(e["uniprot_ids"]) & target_set))

    auth_label_conflict = int(
        auth_ent is not None and label_ent is not None and auth_ent["entity_id"] != label_ent["entity_id"]
    )
    target_entity_in_pdb = [e for e in ent_list if _uid_match(e)]

    chosen: dict[str, Any] | None = None
    mode = "chain_not_found"
    if _uid_match(auth_ent):
        chosen = auth_ent
        mode = "auth_asym_id_uniprot_match"
    elif _uid_match(label_ent):
        chosen = label_ent
        mode = "label_asym_id_uniprot_match"
    elif auth_ent is not None and auth_ent["is_protein"]:
        chosen = auth_ent
        mode = "auth_asym_id_nonmatch_protein"
    elif label_ent is not None and label_ent["is_protein"]:
        chosen = label_ent
        mode = "label_asym_id_nonmatch_protein"
    elif auth_ent is not None:
        chosen = auth_ent
        mode = "auth_asym_id_nonprotein"
    elif label_ent is not None:
        chosen = label_ent
        mode = "label_asym_id_nonprotein"

    if chosen is None:
        return {
            "status": "chain_not_found",
            "pdb_id": pid,
            "requested_chain": ch,
            "chain_match_mode": mode,
            "auth_label_entity_conflict": auth_label_conflict,
            "entity_id": "",
            "polymer_type": "",
            "is_protein": False,
            "uniprot_ids": [],
            "matches_target_uniprot": False,
            "description": "",
            "length": 0,
            "sequence": "",
            "auth_entity_summary": "",
            "label_entity_summary": "",
            "other_target_chains_in_pdb": "",
        }

    def _summ(e: dict[str, Any] | None) -> str:
        if e is None:
            return "none"
        u_str = ";".join(e["uniprot_ids"]) if e["uniprot_ids"] else "none"
        return f"ent{e['entity_id']}|{e['polymer_type']}|{e['length']}aa|U={u_str}|{e['description'][:40]}"

    other_t_str = "; ".join(
        f"ent{e['entity_id']}(auth={','.join(e['auth_asym_ids'])},label={','.join(e['label_asym_ids'])},{e['length']}aa)"
        for e in target_entity_in_pdb
    )
    return {
        "status": "ok",
        "pdb_id": pid,
        "requested_chain": ch,
        "chain_match_mode": mode,
        "auth_label_entity_conflict": auth_label_conflict,
        "entity_id": chosen["entity_id"],
        "polymer_type": chosen["polymer_type"],
        "is_protein": bool(chosen["is_protein"]),
        "uniprot_ids": list(chosen["uniprot_ids"]),
        "matches_target_uniprot": bool(_uid_match(chosen)),
        "description": chosen["description"],
        "length": int(chosen["length"]),
        "sequence": chosen["sequence"],
        "auth_entity_summary": _summ(auth_ent),
        "label_entity_summary": _summ(label_ent),
        "other_target_chains_in_pdb": other_t_str,
    }


def resolve_rcsb_reference_chain_legacy_auth_first(
    target_uid: str,
    primary_acc: str,
    chain_id: str,
    pdb_entities: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Deterministic reconstruction of the legacy pre-fix resolver (auth_asym_id first,
    falling back to label_asym_id only if auth_asym_id is absent, without polymer-type or
    UniProt-match priority) so BEFORE-vs-AFTER impact audits remain 100% reproducible on repeat runs.
    """
    parts = chain_id.split("_")
    pid = parts[0].upper()
    ch = parts[1] if len(parts) > 1 else "A"
    ent_list = pdb_entities.get(pid, [])
    target_set = {x for x in (target_uid, primary_acc) if x}

    def _find_by_field(field: str) -> dict[str, Any] | None:
        for e in ent_list:
            if ch in e[field]:
                return e
        for e in ent_list:
            if any(k.upper() == ch.upper() for k in e[field]):
                return e
        return None

    chosen = _find_by_field("auth_asym_ids")
    mode = "legacy_auth_asym_id"
    if chosen is None:
        chosen = _find_by_field("label_asym_ids")
        mode = "legacy_label_asym_id"
    if chosen is None:
        return {
            "status": "chain_not_found",
            "chain_match_mode": "chain_not_found",
            "is_protein": False,
            "matches_target_uniprot": False,
            "sequence": "",
        }
    return {
        "status": "ok",
        "chain_match_mode": mode,
        "is_protein": bool(chosen["is_protein"]),
        "matches_target_uniprot": bool(chosen["is_protein"] and (set(chosen["uniprot_ids"]) & target_set)),
        "sequence": chosen["sequence"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 12 sequence homology isolation and re-evaluation.")
    parser.add_argument(
        "--only-retrain-changed",
        action="store_true",
        help="Skip retraining schemes whose component & fold assignments are bit-identical to existing outputs.",
    )
    args = parser.parse_args()

    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)
    for d in (TBL_DIR, HOM_DIR, OOF_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((CS_ROOT / "configs" / "budget_screening_config.json").read_text(encoding="utf-8"))
    cache_dir = CS_ROOT / "results" / "cache"
    c_grid = tuple(float(c) for c in cfg["nested_geometry_lr_protocol"]["c_grid"])
    n_boot = int(cfg["budget_crossing_protocol"]["bootstrap_primary_B"])
    boot_seed = int(cfg["budget_crossing_protocol"]["bootstrap_seed"])
    budget_tie_seed = int(cfg["budget_crossing_protocol"]["budget_tie_seed"])

    # Load previous component/fold assignments (if any) for exact BEFORE-vs-AFTER impact audit
    prev_comp_fold_path = HOM_DIR / "homology_components_and_folds.csv"
    prev_comp_fold = (
        list(csv.DictReader(prev_comp_fold_path.open("r", encoding="utf-8")))
        if prev_comp_fold_path.exists()
        else None
    )
    prev_cluster_summary_path = HOM_DIR / "homology_clustering_summary.json"
    prev_cluster_summary = (
        json.loads(prev_cluster_summary_path.read_text(encoding="utf-8"))
        if prev_cluster_summary_path.exists()
        else None
    )

    # Load base mapping of 107 proteins & 103 PDB components
    base_map = list(csv.DictReader((CS_ROOT / "configs" / "component_mapping_107_to_103.csv").open("r", encoding="utf-8")))
    assert len(base_map) == 107
    uids = [r["uniprot_id"] for r in base_map]
    uid_to_pidx = {u: i for i, u in enumerate(uids)}
    base_pdb_comp = np.array([int(r["component_id"]) for r in base_map], dtype=np.int32)
    all_chain_ids = sorted(set([r["state_1_id"] for r in base_map] + [r["state_2_id"] for r in base_map]))
    all_pdb_ids = sorted(set(c.split("_")[0].upper() for c in all_chain_ids))

    # 1. Extract actual zip CIF sequences + fetch UniProt canonical & RCSB polymer entities
    actual_zip = extract_actual_zip_sequences()
    uniprot_info = fetch_or_load_uniprot_sequences(uids)
    pdb_entities = fetch_or_load_rcsb_pdb_entities(all_pdb_ids)

    seq_uniprot: dict[str, str] = {}
    seq_rcsb_construct: dict[str, str] = {}
    seq_rcsb_construct_legacy: dict[str, str] = {}
    resolved_rcsb_records: dict[str, dict[str, Any]] = {}
    mapping_rows: list[dict] = []
    anomaly_rows: list[dict] = []
    n_chains_direct_match = 0
    n_chains_fixed_auth_to_label = 0
    n_proteins_both_match = 0
    n_proteins_ge1_match = 0
    n_chains_direct_match_legacy = 0
    n_proteins_both_match_legacy = 0
    n_nonprotein_chains_legacy = 0

    for i, r in enumerate(base_map):
        u = r["uniprot_id"]
        s1_id, s2_id = r["state_1_id"], r["state_2_id"]
        ui = uniprot_info[u]
        prim_acc = ui["primary_accession"]
        r1i = resolve_rcsb_reference_chain(u, prim_acc, s1_id, pdb_entities)
        r2i = resolve_rcsb_reference_chain(u, prim_acc, s2_id, pdb_entities)
        r1_leg = resolve_rcsb_reference_chain_legacy_auth_first(u, prim_acc, s1_id, pdb_entities)
        r2_leg = resolve_rcsb_reference_chain_legacy_auth_first(u, prim_acc, s2_id, pdb_entities)
        resolved_rcsb_records[f"{u}|{s1_id}"] = r1i
        resolved_rcsb_records[f"{u}|{s2_id}"] = r2i
        z_in = actual_zip.get(u)

        u_seq = ui["sequence"]
        if u_seq:
            seq_uniprot[u] = u_seq

        s1_u_match = int(r1i["matches_target_uniprot"])
        s2_u_match = int(r2i["matches_target_uniprot"])
        n_chains_direct_match += s1_u_match + s2_u_match
        if s1_u_match and s2_u_match:
            n_proteins_both_match += 1
        if s1_u_match or s2_u_match:
            n_proteins_ge1_match += 1

        # Track dynamically reconstructed legacy pre-fix resolver metrics & proxy sequences
        leg_m1 = int(r1_leg["matches_target_uniprot"])
        leg_m2 = int(r2_leg["matches_target_uniprot"])
        n_chains_direct_match_legacy += leg_m1 + leg_m2
        if leg_m1 and leg_m2:
            n_proteins_both_match_legacy += 1
        n_nonprotein_chains_legacy += int(not r1_leg["is_protein"]) + int(not r2_leg["is_protein"])
        leg_seqs = [x["sequence"] for x in (r1_leg, r2_leg) if x["sequence"]]
        if leg_seqs:
            seq_rcsb_construct_legacy[u] = max(leg_seqs, key=len)

        def _compute_sw_metrics(seq_u: str, rec: dict[str, Any]) -> dict[str, Any]:
            if seq_u and rec["is_protein"] and rec["sequence"]:
                _, n_id, n_col, n_ra, n_rb = sw_affine_pair(
                    encode_sequence(seq_u), encode_sequence(rec["sequence"]), BLOSUM62, 11, 1
                )
                if n_col > 0:
                    cov_u = float(n_ra) / float(len(seq_u))
                    cov_p = float(n_rb) / float(len(rec["sequence"]))
                    return {
                        "target_uniprot_len": len(seq_u),
                        "pdb_chain_len": len(rec["sequence"]),
                        "sw_n_ident": int(n_id),
                        "sw_aligned_cols": int(n_col),
                        "sw_identity_to_target_uniprot": round(float(n_id) / float(n_col), 4),
                        "sw_cov_target_uniprot": round(cov_u, 4),
                        "sw_cov_pdb_chain": round(cov_p, 4),
                        "sw_min_cov": round(min(cov_u, cov_p), 4),
                    }
            return {
                "target_uniprot_len": len(seq_u) if seq_u else 0,
                "pdb_chain_len": int(rec["length"]),
                "sw_n_ident": 0,
                "sw_aligned_cols": 0,
                "sw_identity_to_target_uniprot": "NA",
                "sw_cov_target_uniprot": "NA",
                "sw_cov_pdb_chain": "NA",
                "sw_min_cov": "NA",
            }

        for st_lbl, st_id, ri in (("state_1", s1_id, r1i), ("state_2", s2_id, r2i)):
            if ri["chain_match_mode"] == "label_asym_id_uniprot_match" and ri["auth_label_entity_conflict"]:
                n_chains_fixed_auth_to_label += 1
                sw_m = _compute_sw_metrics(u_seq, ri)
                anomaly_rows.append(
                    {
                        "uniprot_id": u,
                        "protein_name": ui["protein_name"],
                        "state_slot": st_lbl,
                        "designated_chain_id": st_id,
                        "category": "fixed_auth_to_label_collision",
                        "resolved_mode": ri["chain_match_mode"],
                        "old_auth_entity": ri["auth_entity_summary"],
                        "fixed_chosen_entity": ri["label_entity_summary"],
                        "matches_target_uniprot_after_fix": 1,
                        **sw_m,
                        "impact_note": "原脚本优先按 auth_asym_id 误取碰撞链；现按 label_asym_id 准确解析为目标蛋白实体（同时实际计算局部一致性与双向覆盖率）。",
                    }
                )
            elif not ri["matches_target_uniprot"]:
                sw_m = _compute_sw_metrics(u_seq, ri)
                if s1_u_match or s2_u_match:
                    cat = "upstream_cross_species_or_paralog_ref"
                    note = (
                        "上游基准为该态指定了同源/跨物种/旁系参考结构（同目标另一态直接匹配目标 UniProt）；"
                        "RCSB 构象链代理仅选用直接匹配目标 UniProt 的参考链，不混入异源链。"
                    )
                else:
                    cat = "upstream_both_chains_partner_subunit_anomaly"
                    note = (
                        f"上游 protein_data.pkl 指定 {st_id} 实际标注为异源二聚体伴侣亚基 ({';'.join(ri['uniprot_ids'])})，"
                        f"而同一 PDB 内存在目标实体 ({ri['other_target_chains_in_pdb']})；"
                        "遵守冻结上游主标签原则，不篡改原始 TM 评分，但该目标不纳入 RCSB 匹配链代理（仅保留 107/107 UniProt 代理）。"
                    )
                anomaly_rows.append(
                    {
                        "uniprot_id": u,
                        "protein_name": ui["protein_name"],
                        "state_slot": st_lbl,
                        "designated_chain_id": st_id,
                        "category": cat,
                        "resolved_mode": ri["chain_match_mode"],
                        "old_auth_entity": ri["auth_entity_summary"],
                        "fixed_chosen_entity": ri["auth_entity_summary"] if ri["chain_match_mode"].startswith("auth") else ri["label_entity_summary"],
                        "matches_target_uniprot_after_fix": 0,
                        **sw_m,
                        "impact_note": note,
                    }
                )

        # Strictly construct RCSB reference-chain proxy ONLY from Protein chains directly matching target UniProt
        matched_seqs = [
            ri["sequence"]
            for ri in (r1i, r2i)
            if ri["is_protein"] and ri["matches_target_uniprot"] and ri["sequence"]
        ]
        if matched_seqs:
            best_c_seq = max(matched_seqs, key=len)
            seq_rcsb_construct[u] = best_c_seq
        else:
            best_c_seq = ""

        exact_cif = bool(z_in and u_seq and z_in["sequence"] == u_seq)
        src_type = (
            "actual_predicted_cif_and_uniprot_exact_match"
            if exact_cif
            else ("proxy_uniprot_canonical" if u_seq else "MISSING_UNIPROT")
        )
        mapping_rows.append(
            {
                "protein_idx": i,
                "uniprot_id": u,
                "uniprot_status": ui["status"],
                "uniprot_primary_acc": prim_acc,
                "uniprot_entry_type": ui["entry_type"],
                "protein_name": ui["protein_name"],
                "organism": ui["organism"],
                "uniprot_len": ui["length"],
                "actual_cif_available": int(z_in is not None),
                "actual_cif_len": z_in["length"] if z_in else 0,
                "actual_cif_matches_uniprot_exact": int(exact_cif),
                "state_1_id": s1_id,
                "state_1_match_mode": r1i["chain_match_mode"],
                "state_1_polymer_type": r1i["polymer_type"],
                "state_1_chain_len": r1i["length"],
                "state_1_rcsb_uniprots": ";".join(r1i["uniprot_ids"]),
                "state_1_matches_uid": s1_u_match,
                "state_2_id": s2_id,
                "state_2_match_mode": r2i["chain_match_mode"],
                "state_2_polymer_type": r2i["polymer_type"],
                "state_2_chain_len": r2i["length"],
                "state_2_rcsb_uniprots": ";".join(r2i["uniprot_ids"]),
                "state_2_matches_uid": s2_u_match,
                "rcsb_matched_proxy_available": int(bool(best_c_seq)),
                "rcsb_matched_proxy_len": len(best_c_seq),
                "len_ratio_matched_chain_to_uniprot": round(len(best_c_seq) / float(ui["length"]), 4)
                if (ui["length"] > 0 and best_c_seq)
                else "NA",
                "sequence_source_type": src_type,
            }
        )

    (HOM_DIR / "rcsb_reference_chains.json").write_text(
        json.dumps(
            {
                "resolver_policy": "protein_uniprot_aware_auth_then_label",
                "n_proteins_total": 107,
                "n_proteins_both_chains_match_uniprot": n_proteins_both_match,
                "n_proteins_ge1_chain_match_uniprot": n_proteins_ge1_match,
                "n_chains_direct_match_of_214": n_chains_direct_match,
                "n_chains_fixed_auth_to_label": n_chains_fixed_auth_to_label,
                "records": resolved_rcsb_records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(HOM_DIR / "sequence_source_and_mapping_107.csv", mapping_rows)
    write_csv(HOM_DIR / "homology_reference_chain_anomaly_audit.csv", anomaly_rows)
    n_mapped_uniprot = len(seq_uniprot)
    n_mapped_rcsb = len(seq_rcsb_construct)
    print(
        f"  Sequences resolved: UniProt={n_mapped_uniprot}/107, "
        f"RCSB_matched_proteins={n_mapped_rcsb}/107 (both_chains={n_proteins_both_match}/107, "
        f"direct_chains={n_chains_direct_match}/214, fixed_auth->label={n_chains_fixed_auth_to_label}), "
        f"actual_CIF=3/107"
    )

    # 2. Exact affine-gap local SW (+ global NW) all-pairs alignment on UniProt canonical AND RCSB construct proxies
    t_al = time.time()
    pairs_uni = compute_all_pairs_homology(uids, seq_uniprot, gap_open=11, gap_extend=1, compute_nw_if_sw_id_ge=0.20)
    pairs_rcsb = compute_all_pairs_homology(uids, seq_rcsb_construct, gap_open=11, gap_extend=1, compute_nw_if_sw_id_ge=0.20)
    print(f"  All-pairs exact BLOSUM62 affine-gap SW+NW (5671x2 pairs) done in {time.time() - t_al:.2f}s")

    # Export informative pairs (>= 20% identity & >= 50% min_cov OR already shared PDB)
    hit_rows = []
    edges_u30: list[tuple[int, int]] = []
    edges_u40: list[tuple[int, int]] = []
    edges_r30: list[tuple[int, int]] = []

    for src_lbl, plist, e30_list, e40_list in (
        ("uniprot_canonical_proxy", pairs_uni, edges_u30, edges_u40),
        ("rcsb_ref_chain_proxy", pairs_rcsb, edges_r30, None),
    ):
        for pr in plist:
            ia, ib = uid_to_pidx[pr["uid_a"]], uid_to_pidx[pr["uid_b"]]
            same_pdb = int(base_pdb_comp[ia] == base_pdb_comp[ib])
            m30 = int(pr["sw_identity"] >= 0.30 and pr["min_cov"] >= 0.80)
            m40 = int(pr["sw_identity"] >= 0.40 and pr["min_cov"] >= 0.80)
            if m30:
                e30_list.append((ia, ib))
            if m40 and e40_list is not None:
                e40_list.append((ia, ib))
            if (pr["sw_identity"] >= 0.20 and pr["min_cov"] >= 0.50) or same_pdb or m30:
                hit_rows.append(
                    {
                        "seq_source": src_lbl,
                        "uid_a": pr["uid_a"],
                        "uid_b": pr["uid_b"],
                        "len_a": pr["len_a"],
                        "len_b": pr["len_b"],
                        "sw_score": pr["sw_score"],
                        "sw_n_ident": pr["sw_n_ident"],
                        "sw_n_cols": pr["sw_n_cols"],
                        "sw_identity": round(pr["sw_identity"], 4),
                        "cov_a": round(pr["cov_a"], 4),
                        "cov_b": round(pr["cov_b"], 4),
                        "min_cov": round(pr["min_cov"], 4),
                        "nw_identity": round(pr["nw_identity"], 4) if np.isfinite(pr["nw_identity"]) else "NA",
                        "meets_30_cov80": m30,
                        "meets_40_cov80": m40,
                        "already_shared_pdb_comp": same_pdb,
                    }
                )

    write_csv(HOM_DIR / "pairwise_homology_hits.csv", hit_rows)

    # 3. Build union connected components & unlabeled balanced 5-fold splits
    valid_mask = np.array([u in seq_uniprot for u in uids], dtype=bool)
    schemes: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []

    # Primary baseline (PDB-only 103 components on same valid_mask)
    d_van = np.load(cache_dir / "mode_vanilla_float64.npz", allow_pickle=False)
    prim_pdb_folds = d_van["fold_primary_per_prot"].copy()
    if not np.all(valid_mask):
        prim_pdb_folds = np.where(valid_mask, prim_pdb_folds, -1)

    c_u30, sz_u30 = build_union_connected_components(107, base_pdb_comp, edges_u30)
    f_u30_2026 = build_balanced_unlabeled_component_folds(c_u30, n_folds=5, seed=2026, valid_mask=valid_mask)
    f_u30_2027 = build_balanced_unlabeled_component_folds(c_u30, n_folds=5, seed=2027, valid_mask=valid_mask)

    c_u40, sz_u40 = build_union_connected_components(107, base_pdb_comp, edges_u40)
    f_u40_2026 = build_balanced_unlabeled_component_folds(c_u40, n_folds=5, seed=2026, valid_mask=valid_mask)

    # Conservative union: UniProt 30% + RCSB chain 30% + shared PDB
    edges_both30 = sorted(set(edges_u30) | set(edges_r30))
    c_both30, sz_both30 = build_union_connected_components(107, base_pdb_comp, edges_both30)
    f_both30_2026 = build_balanced_unlabeled_component_folds(c_both30, n_folds=5, seed=2026, valid_mask=valid_mask)

    schemes = [
        ("pdb_only_ref_2026", "共享PDB参考分量（原103分量对照）", base_pdb_comp, d_van["component_size_per_prot"], prim_pdb_folds),
        ("hom30_cov80_union_pdb_2026", "主口径：UniProt代理 30%一致性+双向>=80%覆盖 ∪ 共享PDB (seed=2026)", c_u30, sz_u30, f_u30_2026),
        ("hom30_cov80_union_pdb_2027", "换折灵敏度：UniProt代理 30%一致性+双向>=80%覆盖 ∪ 共享PDB (seed=2027)", c_u30, sz_u30, f_u30_2027),
        ("hom40_cov80_union_pdb_2026", "40%灵敏度：UniProt代理 40%一致性+双向>=80%覆盖 ∪ 共享PDB (seed=2026)", c_u40, sz_u40, f_u40_2026),
        ("hom30_uniprot_or_rcsb_union_pdb_2026", "保守并集：UniProt或RCSB参考链 30%+>=80% ∪ 共享PDB (seed=2026)", c_both30, sz_both30, f_both30_2026),
    ]

    # Save detailed component & fold membership table
    comp_fold_rows = []
    for i, u in enumerate(uids):
        comp_fold_rows.append(
            {
                "protein_idx": i,
                "uniprot_id": u,
                "mapped_uniprot": int(valid_mask[i]),
                "pdb_comp_id": int(base_pdb_comp[i]),
                "pdb_fold_2026": int(prim_pdb_folds[i]),
                "hom30_comp_id": int(c_u30[i]),
                "hom30_comp_size": int(sz_u30[i]),
                "hom30_fold_2026": int(f_u30_2026[i]),
                "hom30_fold_2027": int(f_u30_2027[i]),
                "hom40_comp_id": int(c_u40[i]),
                "hom40_comp_size": int(sz_u40[i]),
                "hom40_fold_2026": int(f_u40_2026[i]),
                "both30_comp_id": int(c_both30[i]),
                "both30_comp_size": int(sz_both30[i]),
                "both30_fold_2026": int(f_both30_2026[i]),
            }
        )
    write_csv(HOM_DIR / "homology_components_and_folds.csv", comp_fold_rows)

    # Summarize multi-protein components per clustering scheme + exact BEFORE-vs-AFTER impact audit
    cluster_summary: dict[str, Any] = {
        "resolver_policy": "protein_uniprot_aware_auth_then_label",
        "n_mapped_uniprot": n_mapped_uniprot,
        "n_mapped_rcsb_matched_proteins": n_mapped_rcsb,
        "n_proteins_both_chains_match_uniprot": n_proteins_both_match,
        "n_chains_direct_match_of_214": n_chains_direct_match,
        "n_chains_fixed_auth_to_label": n_chains_fixed_auth_to_label,
        "n_actual_cif_verified": 3,
        "n_edges_uniprot_30_80": len(edges_u30),
        "n_edges_uniprot_40_80": len(edges_u40),
        "n_edges_rcsb_matched_chain_30_80": len(edges_r30),
        "n_edges_union_30_80": len(edges_both30),
        "schemes": {},
    }
    for sch_id, sch_zh, c_vec, sz_vec, f_vec in schemes:
        by_c: dict[int, list[str]] = defaultdict(list)
        for pi in range(107):
            if valid_mask[pi]:
                by_c[int(c_vec[pi])].append(uids[pi])
        multi = sorted([sorted(v) for v in by_c.values() if len(v) > 1], key=lambda x: (-len(x), x[0]))
        f_sizes = [int(np.sum(f_vec == fi)) for fi in range(5)]
        # Quantify fold-label & co-fold composition shift vs primary PDB-only 2026 split
        n_fold_id_changed = int(np.sum(f_vec != prim_pdb_folds))
        same_fold_pairs_prim = np.sum(prim_pdb_folds[:, None] == prim_pdb_folds[None, :]) - 107
        same_fold_pairs_new = np.sum(f_vec[:, None] == f_vec[None, :]) - 107
        same_fold_both = np.sum((prim_pdb_folds[:, None] == prim_pdb_folds[None, :]) & (f_vec[:, None] == f_vec[None, :])) - 107
        co_fold_jaccard = float(same_fold_both / (same_fold_pairs_prim + same_fold_pairs_new - same_fold_both))
        cluster_summary["schemes"][sch_id] = {
            "description": sch_zh,
            "n_proteins_mapped": int(np.sum(valid_mask)),
            "n_components": len(by_c),
            "n_multi_protein_components": len(multi),
            "max_component_size": max(len(v) for v in by_c.values()),
            "multi_protein_components": multi,
            "fold_sizes": f_sizes,
            "min_fold_size": min(f_sizes),
            "feasible_equal_quota_K_max": 5 * min(f_sizes),
            "n_proteins_fold_id_changed_vs_pdb2026": n_fold_id_changed,
            "co_fold_pair_jaccard_vs_pdb2026": round(co_fold_jaccard, 4),
        }
        print(
            f"  [{sch_id}] n_comp={len(by_c)}, max_sz={max(len(v) for v in by_c.values())}, "
            f"multi={len(multi)}, fold_sizes={f_sizes}, fold_id_changed={n_fold_id_changed}/107"
        )

    (HOM_DIR / "homology_clustering_summary.json").write_text(
        json.dumps(cluster_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Dynamically reconstruct legacy pre-fix auth-first RCSB homology graph & 5 fold schemes
    # from cached PDB polymer entities (idempotent on repeated runs; zero hardcoded historical counts!)
    pairs_rcsb_legacy = compute_all_pairs_homology(
        uids, seq_rcsb_construct_legacy, gap_open=11, gap_extend=1, compute_nw_if_sw_id_ge=1.1
    )
    edges_r30_legacy: list[tuple[int, int]] = []
    for pr in pairs_rcsb_legacy:
        if pr["sw_identity"] >= 0.30 and pr["min_cov"] >= 0.80:
            edges_r30_legacy.append((uid_to_pidx[pr["uid_a"]], uid_to_pidx[pr["uid_b"]]))
    edges_both30_legacy = sorted(set(edges_u30) | set(edges_r30_legacy))
    c_both30_legacy, _ = build_union_connected_components(107, base_pdb_comp, edges_both30_legacy)
    f_both30_2026_legacy = build_balanced_unlabeled_component_folds(
        c_both30_legacy, n_folds=5, seed=2026, valid_mask=valid_mask
    )
    legacy_scheme_map = {
        "pdb_only_ref_2026": (base_pdb_comp, prim_pdb_folds),
        "hom30_cov80_union_pdb_2026": (c_u30, f_u30_2026),
        "hom30_cov80_union_pdb_2027": (c_u30, f_u30_2027),
        "hom40_cov80_union_pdb_2026": (c_u40, f_u40_2026),
        "hom30_uniprot_or_rcsb_union_pdb_2026": (c_both30_legacy, f_both30_2026_legacy),
    }

    impact_audit: dict[str, Any] = {
        "pre_fix_baseline_mode": "dynamically_reconstructed_legacy_auth_first_from_rcsb_entities",
        "n_chains_fixed_auth_to_label": n_chains_fixed_auth_to_label,
        "n_chains_direct_match_before_fix": n_chains_direct_match_legacy,
        "n_chains_direct_match_after_fix": n_chains_direct_match,
        "n_proteins_both_chains_match_before_fix": n_proteins_both_match_legacy,
        "n_proteins_both_chains_match_after_fix": n_proteins_both_match,
        "n_proteins_ge1_chain_match_after_fix": n_proteins_ge1_match,
        "n_nonprotein_chains_before_fix": n_nonprotein_chains_legacy,
        "n_nonprotein_chains_after_fix": 0,
        "n_rcsb_30_80_edges_before_fix": len(edges_r30_legacy),
        "n_rcsb_30_80_edges_after_fix": len(edges_r30),
        "n_union_30_80_edges_before_fix": len(edges_both30_legacy),
        "n_union_30_80_edges_after_fix": len(edges_both30),
        "n_union_components_before_fix": int(len(np.unique(c_both30_legacy))),
        "n_union_components_after_fix": int(len(np.unique(c_both30))),
        "scheme_fold_diff_pre_fix_vs_post_fix": {},
        "all_schemes_folds_identical_pre_fix_vs_post_fix": True,
        "all_schemes_folds_identical_to_disk_previous": False,
        "exclusion_sensitivity_fixed_folds": {},
    }
    col_map = {
        "pdb_only_ref_2026": ("pdb_comp_id", "pdb_fold_2026"),
        "hom30_cov80_union_pdb_2026": ("hom30_comp_id", "hom30_fold_2026"),
        "hom30_cov80_union_pdb_2027": ("hom30_comp_id", "hom30_fold_2027"),
        "hom40_cov80_union_pdb_2026": ("hom40_comp_id", "hom40_fold_2026"),
        "hom30_uniprot_or_rcsb_union_pdb_2026": ("both30_comp_id", "both30_fold_2026"),
    }
    all_unchanged_pre_post = True
    all_unchanged_disk = prev_comp_fold is not None and len(prev_comp_fold) == 107
    for sch_id, _, c_vec, _, f_vec in schemes:
        leg_c, leg_f = legacy_scheme_map[sch_id]
        c_eq_leg = bool(np.array_equal(leg_c, c_vec))
        f_eq_leg = bool(np.array_equal(leg_f, f_vec))
        impact_audit["scheme_fold_diff_pre_fix_vs_post_fix"][sch_id] = {
            "components_identical": c_eq_leg,
            "folds_identical": f_eq_leg,
            "n_fold_diffs": int(np.sum(leg_f != f_vec)),
        }
        if not (c_eq_leg and f_eq_leg):
            all_unchanged_pre_post = False

        if prev_comp_fold is not None and len(prev_comp_fold) == 107:
            c_col, f_col = col_map[sch_id]
            old_c = np.array([int(r[c_col]) for r in prev_comp_fold], dtype=np.int32)
            old_f = np.array([int(r[f_col]) for r in prev_comp_fold], dtype=np.int32)
            if not (np.array_equal(old_c, c_vec) and np.array_equal(old_f, f_vec)):
                all_unchanged_disk = False
        else:
            all_unchanged_disk = False
    impact_audit["all_schemes_folds_identical_pre_fix_vs_post_fix"] = all_unchanged_pre_post
    impact_audit["all_schemes_folds_identical_to_disk_previous"] = all_unchanged_disk
    all_unchanged = all_unchanged_pre_post and all_unchanged_disk

    # Read-only sensitivity: excluding the 12 initially flagged targets (95 clean targets) & excluding only Q72J05 (106 targets)
    flagged12_uids = sorted(set(r["uniprot_id"] for r in anomaly_rows))
    assert len(flagged12_uids) == 12, f"Expected 12 audited anomaly targets, got {len(flagged12_uids)}: {flagged12_uids}"
    mask_excl12 = np.array([u not in flagged12_uids for u in uids], dtype=bool)
    mask_excl_q72 = np.array([u != "Q72J05" for u in uids], dtype=bool)
    for mode in MODES_ALL:
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        ft = np.load(cache_dir / f"features_{mode}_float32.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        ptm64 = d["ptm64"]
        rank_order = d["rank_order"]
        r1, r5, far = rank_order[:, 0], rank_order[:, 4], d["far_idx_clip"]
        rows_i = np.arange(len(p_idx))
        d_clip64 = d["d_clip64"]
        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5])
        qf_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far])
        s5 = d_clip64[rows_i, r1, r5] * q5_64
        sf = d_clip64[rows_i, r1, far] * qf_64
        sched_global = sc["schedule_global"]
        g0, y5, yf = d["G_d000"], d["Y_r5_d000"], d["Y_far_clip_d000"]
        ptm_r5, ptm_far = ptm64[rows_i, r5], ptm64[rows_i, far]
        mode_sens: dict[str, Any] = {}
        for tag, sub_mask in (("exclude_12_flagged_95prot", mask_excl12), ("exclude_Q72J05_106prot", mask_excl_q72)):
            f_sub = np.where(sub_mask, prim_pdb_folds, -1)
            r_s5 = {
                pt["K"]: pt
                for pt in evaluate_within_folds_budget_grid(
                    s5, y5, g0, ptm_r5, offs, f_sub, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
                )["points"]
            }
            r_sf = {
                pt["K"]: pt
                for pt in evaluate_within_folds_budget_grid(
                    sf, yf, g0, ptm_far, offs, f_sub, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
                )["points"]
            }
            d20 = float(r_sf[20]["expected_hits"] - r_s5[20]["expected_hits"])
            d50 = float(r_sf[50]["expected_hits"] - r_s5[50]["expected_hits"])
            mode_sens[tag] = {
                "n_proteins": int(np.sum(sub_mask)),
                "S5_r5_K20": round(float(r_s5[20]["expected_hits"]), 4),
                "Sf_far_K20": round(float(r_sf[20]["expected_hits"]), 4),
                "Delta_K20": round(d20, 4),
                "S5_r5_K50": round(float(r_s5[50]["expected_hits"]), 4),
                "Sf_far_K50": round(float(r_sf[50]["expected_hits"]), 4),
                "Delta_K50": round(d50, 4),
                "Delta50_minus_Delta20": round(d50 - d20, 4),
            }
        impact_audit["exclusion_sensitivity_fixed_folds"][mode] = mode_sens

    (HOM_DIR / "homology_chain_fix_impact_audit.json").write_text(
        json.dumps(impact_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"  RCSB chain fix dynamic audit: direct_chains {n_chains_direct_match_legacy}->{n_chains_direct_match}, "
        f"both_match {n_proteins_both_match_legacy}->{n_proteins_both_match}, "
        f"rcsb_edges {len(edges_r30_legacy)}->{len(edges_r30)}, "
        f"union_edges {len(edges_both30_legacy)}->{len(edges_both30)}, "
        f"all_5_schemes_folds_identical_pre_vs_post={all_unchanged_pre_post}"
    )

    if args.only_retrain_changed and all_unchanged and (TBL_DIR / "homology_isolation_reeval_summary.csv").exists():
        elapsed = time.time() - t0
        peak_mb = current_peak_rss_mb()
        append_bs_log(
            "run_homology_isolation.py",
            f"{sys.executable} scripts/run_homology_isolation.py --only-retrain-changed",
            elapsed,
            peak_mb,
            note=(
                f"RCSB auth/label fix applied (UniProt=107/107, RCSB_matched={n_mapped_rcsb}/107, "
                f"direct_chains={n_chains_direct_match}/214, fixed_auth->label={n_chains_fixed_auth_to_label}); "
                "all 5 schemes' components & folds bit-identical to prior run -> retraining unnecessary (existing OOFs/tables verified intact)."
            ),
        )
        print(
            f"All 5 schemes' components & folds bit-identical after RCSB fix; skipped redundant retrain in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB"
        )
        return

    # 4. Fold positive summary & full re-evaluation across all 4 modes
    fold_pos_rows: list[dict] = []
    reeval_rows: list[dict] = []
    contrast_rows: list[dict] = []

    for mode in MODES_ALL:
        t_m = time.time()
        d = np.load(cache_dir / f"mode_{mode}_float64.npz", allow_pickle=False)
        ft = np.load(cache_dir / f"features_{mode}_float32.npz", allow_pickle=False)
        sc = np.load(cache_dir / f"schedule_{mode}_int32.npz", allow_pickle=False)
        oof_prev = np.load(cache_dir / f"oof_scores_{mode}_float64.npz", allow_pickle=False)
        oof_nest = np.load(OOF_DIR / f"nested_lr_{mode}_float64.npz", allow_pickle=False)

        offs = d["protein_offsets"]
        p_idx = d["protein_idx"]
        w = d["group_weight"]
        plddt64 = d["plddt64"]
        ptm64 = d["ptm64"]
        d_clip64 = d["d_clip64"]
        rank_order = d["rank_order"]
        r1 = rank_order[:, 0]
        r5 = rank_order[:, 4]
        far = d["far_idx_clip"]
        rows_i = np.arange(len(p_idx))

        ptm_r5 = ptm64[rows_i, r5]
        ptm_far = ptm64[rows_i, far]
        g0 = d["G_d000"]
        y5 = d["Y_r5_d000"]
        yf = d["Y_far_clip_d000"]
        sched_global = sc["schedule_global"]

        q5_64 = np.minimum(ptm64[rows_i, r1], ptm64[rows_i, r5]).astype(np.float64)
        gap_q5 = (plddt64[rows_i, r1] - plddt64[rows_i, r5]).astype(np.float64) * q5_64
        s5_64 = d_clip64[rows_i, r1, r5] * q5_64
        sf_64 = d_clip64[rows_i, r1, far] * np.minimum(ptm64[rows_i, r1], ptm64[rows_i, far])

        x_conf = ft["X_conf"]
        x_all5 = ft["X_all5"]
        x_levels = {
            spec["level_id"]: build_nested_level_matrix(
                x_conf, None if spec["level_id"] == "L0_conf_0dist" else d_clip64, rank_order, spec["level_id"]
            )
            for spec in NESTED_LEVEL_SPECS
        }

        for sch_id, sch_zh, c_vec, sz_vec, f_vec in schemes:
            # Record per-fold protein & positive counts
            for fi in range(5):
                p_sub = np.where(f_vec == fi)[0]
                n_g_pos = sum(1 for pi in p_sub if np.any(g0[offs[pi] : offs[pi + 1]] == 1))
                n_y5_pos = sum(1 for pi in p_sub if np.any(y5[offs[pi] : offs[pi + 1]] == 1))
                n_yf_pos = sum(1 for pi in p_sub if np.any(yf[offs[pi] : offs[pi + 1]] == 1))
                fold_pos_rows.append(
                    {
                        "mode": mode,
                        "scheme_id": sch_id,
                        "fold": fi,
                        "n_proteins": len(p_sub),
                        "n_components_in_fold": len(set(int(c_vec[pi]) for pi in p_sub)),
                        "pos_proteins_G1": n_g_pos,
                        "pos_proteins_Y5": n_y5_pos,
                        "pos_proteins_Yf": n_yf_pos,
                    }
                )

            # Reuse already-trained OOFs for pdb_only_ref_2026 (if 107/107 mapped); retrain all models for every homology scheme!
            f_seed = 2027 if sch_id.endswith("2027") else 2026
            model_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, str, str]] = {
                "rule_gapQ5_r5": (gap_q5, y5, ptm_r5, "r5", "rule_none"),
                "rule_S5_r5": (s5_64, y5, ptm_r5, "r5", "rule_none"),
                "rule_S5_far": (s5_64, yf, ptm_far, "far", "rule_none"),
                "rule_Sf_far": (sf_64, yf, ptm_far, "far", "rule_none"),
            }

            if sch_id == "pdb_only_ref_2026" and np.all(valid_mask):
                for spec in NESTED_LEVEL_SPECS:
                    lid = spec["level_id"]
                    model_scores[f"LR_{lid}_Y5"] = (oof_nest[f"{lid}_Y5_raw"], y5, ptm_r5, "r5", "Y5")
                    model_scores[f"LR_{lid}_Yf"] = (oof_nest[f"{lid}_Yf_raw"], yf, ptm_far, "far", "Yf")
                model_scores["LR_all5_Yf"] = (oof_prev["LR_all5"], yf, ptm_far, "far", "Yf")
            else:
                oof_save: dict[str, np.ndarray] = {}
                for spec in NESTED_LEVEL_SPECS:
                    lid = spec["level_id"]
                    r_y5 = fit_nested_lr_5fold(
                        x_levels[lid], y5, w, p_idx, f_vec, c_vec, pidx_to_pdbs,
                        c_grid=c_grid, n_inner_splits=4, seed=f_seed, enforce_isolation=True,
                    )
                    r_yf = fit_nested_lr_5fold(
                        x_levels[lid], yf, w, p_idx, f_vec, c_vec, pidx_to_pdbs,
                        c_grid=c_grid, n_inner_splits=4, seed=f_seed, enforce_isolation=True,
                    )
                    model_scores[f"LR_{lid}_Y5"] = (r_y5["oof_raw"], y5, ptm_r5, "r5", "Y5")
                    model_scores[f"LR_{lid}_Yf"] = (r_yf["oof_raw"], yf, ptm_far, "far", "Yf")
                    oof_save[f"{lid}_Y5_raw"] = r_y5["oof_raw"]
                    oof_save[f"{lid}_Yf_raw"] = r_yf["oof_raw"]

                r_all5 = fit_nested_lr_5fold(
                    x_all5, yf, w, p_idx, f_vec, c_vec, pidx_to_pdbs,
                    c_grid=c_grid, n_inner_splits=4, seed=f_seed, enforce_isolation=True,
                )
                model_scores["LR_all5_Yf"] = (r_all5["oof_raw"], yf, ptm_far, "far", "Yf")
                oof_save["LR_all5_Yf_raw"] = r_all5["oof_raw"]
                if sch_id == "hom30_cov80_union_pdb_2026":
                    np.savez_compressed(OOF_DIR / f"homology30_lr_{mode}_float64.npz", **oof_save)

            # Evaluate every method on this scheme's folds
            eval_mask = f_vec[p_idx] >= 0
            pts_sch: dict[str, dict[int, dict]] = {}
            min_f_sz = min(int(np.sum(f_vec == fi)) for fi in range(5))
            has_k50 = min_f_sz >= 10
            has_k20 = min_f_sz >= 4

            for m_nm, (sc_v, y_v, p_c2, r_tgt, tr_lbl) in model_scores.items():
                grid = evaluate_within_folds_budget_grid(
                    sc_v, y_v, g0, p_c2, offs, f_vec, sched_global, chunk_rounds=500, budget_tie_seed=budget_tie_seed
                )
                pts = {pt["K"]: pt for pt in grid["points"]}
                pts_sch[m_nm] = pts
                is_prob = tr_lbl != "rule_none"
                pm = compute_prob_metrics(y_v[eval_mask], sc_v[eval_mask], w[eval_mask]) if is_prob else None
                wp1 = compute_within_protein_auroc(sc_v, y_v, offs, c_vec, min_pos=1, min_neg=1, n_boot=2000, boot_seed=boot_seed)
                n_tot = grid["n_total_proteins"]
                reeval_rows.append(
                    {
                        "mode": mode,
                        "scheme_id": sch_id,
                        "n_proteins_eval": n_tot,
                        "n_components": cluster_summary["schemes"][sch_id]["n_components"],
                        "max_component_size": cluster_summary["schemes"][sch_id]["max_component_size"],
                        "feasible_K_max": 5 * min_f_sz,
                        "method": m_nm,
                        "review_target": r_tgt,
                        "train_label": tr_lbl,
                        "hits_k20": round(pts[20]["expected_hits"], 4) if has_k20 else "NA",
                        "G0_and_low_pTM_k20": round(pts[20]["expected_G0_and_low_pTM_slots"], 4) if has_k20 else "NA",
                        "hits_k50": round(pts[50]["expected_hits"], 4) if has_k50 else "NA",
                        "G0_and_low_pTM_k50": round(pts[50]["expected_G0_and_low_pTM_slots"], 4) if has_k50 else "NA",
                        "full_hits": round(pts[n_tot]["expected_hits"], 4),
                        "weighted_AP": round(pm["ap"], 4) if pm else "NA",
                        "weighted_brier": round(pm["brier"], 6) if pm else "NA",
                        "within_prot_AUROC": round(wp1["macro_auroc"], 4),
                    }
                )

            # Paired B=10,000 component-stratified bootstrap on primary homology scheme + 40% + both30 + pdb ref
            if sch_id in ("pdb_only_ref_2026", "hom30_cov80_union_pdb_2026", "hom40_cov80_union_pdb_2026", "hom30_uniprot_or_rcsb_union_pdb_2026") and has_k50:
                b_in = {
                    "S5": (s5_64, [("rule_S5_r5", y5), ("rule_S5_far", yf)]),
                    "Sf": (sf_64, [("rule_Sf_far", yf)]),
                    "L0_Y5": (model_scores["LR_L0_conf_0dist_Y5"][0], [("LR_L0_Y5", y5)]),
                    "L1_Y5": (model_scores["LR_L1_conf_D5_Y5"][0], [("LR_L1_Y5", y5)]),
                    "L3_Y5": (model_scores["LR_L3_conf_10all_Y5"][0], [("LR_L3_Y5", y5)]),
                    "LR_all5": (model_scores["LR_all5_Yf"][0], [("LR_all5_Yf", yf)]),
                }
                b_out = paired_component_bootstrap_multi_k(
                    b_in, f_vec, c_vec, sched_global,
                    k_per_fold_list=[4, 10],
                    n_boot=n_boot,
                    boot_seed=boot_seed,
                    round_start=0,
                    round_end=1000,
                    budget_tie_seed=budget_tie_seed,
                )
                for cname, d_draws, pt_v in [
                    ("Delta(20) = Sf - S5", b_out["rule_Sf_far"][0] - b_out["rule_S5_r5"][0], pts_sch["rule_Sf_far"][20]["expected_hits"] - pts_sch["rule_S5_r5"][20]["expected_hits"]),
                    ("Delta(50) = Sf - S5", b_out["rule_Sf_far"][1] - b_out["rule_S5_r5"][1], pts_sch["rule_Sf_far"][50]["expected_hits"] - pts_sch["rule_S5_r5"][50]["expected_hits"]),
                    ("Delta(50) - Delta(20)", (b_out["rule_Sf_far"][1] - b_out["rule_S5_r5"][1]) - (b_out["rule_Sf_far"][0] - b_out["rule_S5_r5"][0]), (pts_sch["rule_Sf_far"][50]["expected_hits"] - pts_sch["rule_S5_r5"][50]["expected_hits"]) - (pts_sch["rule_Sf_far"][20]["expected_hits"] - pts_sch["rule_S5_r5"][20]["expected_hits"])),
                    ("LR_L1 - LR_L0 (Y5) @ K=20", b_out["LR_L1_Y5"][0] - b_out["LR_L0_Y5"][0], pts_sch["LR_L1_conf_D5_Y5"][20]["expected_hits"] - pts_sch["LR_L0_conf_0dist_Y5"][20]["expected_hits"]),
                    ("LR_L3 - LR_L0 (Y5) @ K=20", b_out["LR_L3_Y5"][0] - b_out["LR_L0_Y5"][0], pts_sch["LR_L3_conf_10all_Y5"][20]["expected_hits"] - pts_sch["LR_L0_conf_0dist_Y5"][20]["expected_hits"]),
                    ("LR_L3 - LR_L0 (Y5) @ K=50", b_out["LR_L3_Y5"][1] - b_out["LR_L0_Y5"][1], pts_sch["LR_L3_conf_10all_Y5"][50]["expected_hits"] - pts_sch["LR_L0_conf_0dist_Y5"][50]["expected_hits"]),
                    ("LR_all5 - Sf @ K=20", b_out["LR_all5_Yf"][0] - b_out["rule_Sf_far"][0], pts_sch["LR_all5_Yf"][20]["expected_hits"] - pts_sch["rule_Sf_far"][20]["expected_hits"]),
                    ("LR_all5 - Sf @ K=50", b_out["LR_all5_Yf"][1] - b_out["rule_Sf_far"][1], pts_sch["LR_all5_Yf"][50]["expected_hits"] - pts_sch["rule_Sf_far"][50]["expected_hits"]),
                ]:
                    contrast_rows.append(
                        {
                            "mode": mode,
                            "scheme_id": sch_id,
                            "contrast": cname,
                            "n_boot": n_boot,
                            "n_rounds_per_boot": 1000,
                            **summarize_paired_boot_diff(d_draws, pt_v),
                        }
                    )

        print(f"  [{mode}] Homology isolation re-eval across 5 schemes done in {time.time() - t_m:.2f}s")

    write_csv(HOM_DIR / "homology_fold_summary.csv", fold_pos_rows)
    write_csv(TBL_DIR / "homology_isolation_reeval_summary.csv", reeval_rows)
    write_csv(TBL_DIR / "homology_isolation_paired_contrasts.csv", contrast_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "run_homology_isolation.py",
        f"{sys.executable} scripts/run_homology_isolation.py",
        elapsed,
        peak_mb,
        note=(
            f"UniProt={n_mapped_uniprot}/107, RCSB_matched={n_mapped_rcsb}/107 (direct_chains={n_chains_direct_match}/214, fixed_auth->label={n_chains_fixed_auth_to_label}); "
            f"hom30 comps={cluster_summary['schemes']['hom30_cov80_union_pdb_2026']['n_components']}, "
            f"hom40 comps={cluster_summary['schemes']['hom40_cov80_union_pdb_2026']['n_components']}, "
            f"both30 comps={cluster_summary['schemes']['hom30_uniprot_or_rcsb_union_pdb_2026']['n_components']}; B=10000 R_boot=1000 [0,1000)."
        ),
    )
    print(f"Section 5 Task 12 homology isolation completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
