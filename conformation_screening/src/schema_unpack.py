"""Task 03: Unified 4-mode canonical key unpacking, validation, extra-ref alignment,
and structure archive content-deduplication audit.
"""
from __future__ import annotations

import hashlib
import pickle
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.runtime import DOWNLOADS_DIR

MODES_ALL = ("vanilla", "afsample2", "msa_subsampling", "clustering")
EXPECTED_GROUP_COUNTS = {
    "vanilla": 21400,
    "afsample2": 21400,
    "msa_subsampling": 21400,
    "clustering": 45370,
}

SEED_SAMPLE_RE = re.compile(r"seed-(\d+)_sample-(\d+)")
FRAC_RE = re.compile(r"^(?:tm_scores_(?:afsample2|x_masking)_)?fraction_(\d+(?:\.\d+)?)$", re.I)
DEPTH_RE = re.compile(r"^(?:tm_scores_msa_subsampling_)?depth_(\d+)$", re.I)


def load_raw_proteins(pkl_path: Path | None = None) -> list[Any]:
    """Read-only load of sorted 107 ProteinData instances from protein_data.pkl."""
    p = pkl_path or (DOWNLOADS_DIR / "protein_data.pkl")
    helper_dir = str(p.parent)
    if helper_dir not in sys.path:
        sys.path.insert(0, helper_dir)
    from TM_score_analysis import ProteinData, StateStats  # type: ignore
    import __main__

    setattr(__main__, "ProteinData", ProteinData)
    setattr(__main__, "StateStats", StateStats)
    with p.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list) or len(data) != 107:
        raise AssertionError(f"Expected list of 107 ProteinData, got {type(data)} len={len(data)}")
    return sorted(data, key=lambda x: str(x.uniprot_id))


def normalize_candidate_key(
    file_str: str,
    subdir: str,
    mode: str,
    uniprot_id: str,
    is_extra_ref: bool = False,
) -> tuple[str, int, int, str]:
    """Normalize a raw (file_str, subdir) pair to (condition_norm, seed_int, sample_int, raw_tag).

    Raises ValueError on any unparseable or unexpected format; never falls back to row order.
    """
    m = SEED_SAMPLE_RE.search(file_str)
    if not m:
        raise ValueError(f"Cannot parse seed/sample from {file_str!r} (subdir={subdir!r}, mode={mode})")
    seed_int = int(m.group(1))
    sample_int = int(m.group(2))
    uid_lo = uniprot_id.lower()
    sub = subdir.strip()
    sub_lo = sub.lower()
    raw_tag = ""

    if mode == "vanilla":
        if is_extra_ref:
            if sub_lo != "tm_scores_vanilla":
                raise ValueError(f"Unexpected vanilla extra_ref subdir: {subdir!r}")
            raw_tag = sub_lo
        elif sub_lo != "":
            raise ValueError(f"Unexpected vanilla subdir: {subdir!r}")
        cond = ""
    elif mode == "afsample2":
        fm = FRAC_RE.match(sub_lo)
        if not fm:
            raise ValueError(f"Unexpected afsample2 subdir: {subdir!r} (extra={is_extra_ref})")
        if is_extra_ref:
            if "x_masking" in sub_lo:
                raw_tag = "x_masking"
            elif "afsample2" in sub_lo:
                raw_tag = "afsample2"
            else:
                raise ValueError(f"Unexpected afsample2 extra_ref prefix: {subdir!r}")
        cond = f"fraction_{float(fm.group(1)):.1f}"
    elif mode == "msa_subsampling":
        dm = DEPTH_RE.match(sub_lo)
        if not dm:
            raise ValueError(f"Unexpected msa_subsampling subdir: {subdir!r} (extra={is_extra_ref})")
        cond = f"depth_{int(dm.group(1))}"
        raw_tag = "tm_scores_msa_subsampling" if is_extra_ref else ""
    elif mode == "clustering":
        if is_extra_ref:
            if not sub_lo.startswith("tm_scores_clustering_"):
                raise ValueError(f"Unexpected clustering extra_ref subdir: {subdir!r}")
            c_part = sub_lo[len("tm_scores_clustering_") :]
            if c_part.endswith(".tgz"):
                c_part = c_part[:-4]
            if c_part.startswith(uid_lo + uid_lo):
                c_part = c_part[len(uid_lo) :]
            cond = c_part
            raw_tag = "tm_scores_clustering_tgz"
        elif sub_lo != "":
            c_part = sub_lo
            if c_part.startswith(uid_lo + uid_lo):
                c_part = c_part[len(uid_lo) :]
            cond = c_part
            raw_tag = "subdir_cluster"
        else:
            # Cluster ID stored in first path segment of file_str, e.g. p98194_401/seed-1_sample-4/model.cif
            parts = file_str.split("/")
            if len(parts) < 3:
                raise ValueError(f"Missing cluster path prefix in {file_str!r}")
            c_part = parts[0].lower()
            if c_part.startswith(uid_lo + uid_lo):
                c_part = c_part[len(uid_lo) :]
            cond = c_part
            raw_tag = "path_prefix_cluster"
        if not cond.startswith(f"{uid_lo}_") or "/" in cond or cond.endswith(".tgz"):
            raise ValueError(f"Malformed normalized clustering condition {cond!r} for {uniprot_id} from {(file_str, subdir)!r}")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return cond, seed_int, sample_int, raw_tag


def canonical_candidate_id(uniprot_id: str, mode: str, cond: str, seed: int, sample: int) -> str:
    """Stable canonical string key for a candidate."""
    return f"{uniprot_id}|{mode}|{cond}|seed-{seed}|sample-{sample}"


def canonical_tie_priority(tie_seed: int, cand_key: str) -> int:
    """Deterministic uint64 priority derived ONLY from (tie_seed, canonical_candidate_key).

    Strictly independent of labels, input order, and presence/ordering of other groups.
    """
    digest = hashlib.sha256(f"{int(tie_seed)}|{cand_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _build_source_map(
    raw_dict: dict[tuple[str, str], float],
    mode: str,
    uniprot_id: str,
    source_name: str,
    is_extra_ref: bool = False,
) -> tuple[dict[tuple[str, int, int], float], dict[tuple[str, int, int], tuple[str, str]], Counter]:
    """Convert raw dict to canonical map, asserting zero key collisions and finite values."""
    val_map: dict[tuple[str, int, int], float] = {}
    raw_map: dict[tuple[str, int, int], tuple[str, str]] = {}
    tags: Counter = Counter()
    for (f_str, sub), v in raw_dict.items():
        cond, seed_i, samp_i, tag = normalize_candidate_key(f_str, sub, mode, uniprot_id, is_extra_ref=is_extra_ref)
        ck = (cond, seed_i, samp_i)
        if ck in val_map:
            raise AssertionError(
                f"Key collision in {uniprot_id} [{mode}] {source_name}: "
                f"{raw_map[ck]!r} and {(f_str, sub)!r} both map to {ck!r}"
            )
        fv = float(v)
        val_map[ck] = fv
        raw_map[ck] = (f_str, sub)
        if tag:
            tags[tag] += 1
    return val_map, raw_map, tags


def unpack_all_four_modes(
    proteins: list[Any],
    tie_seed: int = 20261213,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, np.ndarray], list[dict], list[dict]]:
    """Unpack all 4 modes with full key-alignment & 25-element directed matrix assertions.

    Returns:
      mode_data: dict[mode -> dict of numpy arrays (ragged CSR by protein_offsets)]
      audit: structured audit dictionary
      extra_refs_payload: aligned float64 arrays for P98194 and Q9NR30 extra references
      per_protein_rows: per-protein counts & ranges table rows
      mapping_samples: representative raw->canonical mapping rows across all sources
    """
    n_prot = len(proteins)
    uniprot_ids = np.array([str(p.uniprot_id) for p in proteins], dtype="<U16")
    state_1_ids = np.array([str(p.state_1_id) for p in proteins], dtype="<U16")
    state_2_ids = np.array([str(p.state_2_id) for p in proteins], dtype="<U16")
    dep1 = np.array([str(p.deposition_status1) for p in proteins], dtype="<U16")
    dep2 = np.array([str(p.deposition_status2) for p in proteins], dtype="<U16")
    ref_tm_pair64 = np.array(
        [[float(p.reference_tm_score_to_each_other[0]), float(p.reference_tm_score_to_each_other[1])] for p in proteins],
        dtype=np.float64,
    )

    mode_data: dict[str, dict[str, np.ndarray]] = {}
    extra_refs_payload: dict[str, np.ndarray] = {}
    per_protein_counts: dict[str, dict[str, int]] = {str(p.uniprot_id): {} for p in proteins}
    mapping_samples: list[dict] = []
    anomalies: list[dict] = []
    mode_audits: dict[str, Any] = {}

    for mode in MODES_ALL:
        p_offsets = np.zeros(n_prot + 1, dtype=np.int32)
        grp_prot_idx: list[int] = []
        grp_conds: list[str] = []
        grp_seeds: list[int] = []
        grp_weights: list[float] = []

        pl_list: list[np.ndarray] = []
        pt_list: list[np.ndarray] = []
        pa_list: list[np.ndarray] = []
        mp_list: list[np.ndarray] = []
        t1_list: list[np.ndarray] = []
        t2_list: list[np.ndarray] = []
        pw_list: list[np.ndarray] = []
        tie_list: list[np.ndarray] = []

        extra_ref_audit: dict[str, Any] = {}
        max_asym = 0.0
        n_mp_nan = 0
        n_pw_gt_1 = 0
        n_sym_gt_1 = 0

        for p_idx, p in enumerate(proteins):
            uid = str(p.uniprot_id)
            s1, s2 = p.get_mode_data(mode)
            if s1 is None or s2 is None:
                raise AssertionError(f"Missing mode {mode} for {uid}")

            tm1_map, tm1_raw, _ = _build_source_map(s1.tm_score_per_input_and_subdir, mode, uid, "tm_ref1")
            tm2_map, _, _ = _build_source_map(s2.tm_score_per_input_and_subdir, mode, uid, "tm_ref2")
            pl_map, pl_raw, _ = _build_source_map(p.confidence_scores["average_pLDDT"][mode], mode, uid, "average_pLDDT")
            pt_map, _, _ = _build_source_map(p.confidence_scores["pTM"][mode], mode, uid, "pTM")
            pa_map, _, _ = _build_source_map(p.confidence_scores["average_PAE"][mode], mode, uid, "average_PAE")
            mp_map, mp_raw, _ = _build_source_map(p.molprobity_scores[mode], mode, uid, "molprobity")

            # Assert exact candidate key set equality across all 6 per-candidate sources
            k_ref = set(tm1_map.keys())
            for sname, smap in [
                ("tm_ref2", tm2_map),
                ("average_pLDDT", pl_map),
                ("pTM", pt_map),
                ("average_PAE", pa_map),
                ("molprobity", mp_map),
            ]:
                if set(smap.keys()) != k_ref:
                    raise AssertionError(f"Candidate key set mismatch in {uid} [{mode}] for {sname}")

            # Build pairwise directed map with collision assertion
            pw_raw_dict = p.prediction_pairwise_tm_scores[mode]
            pw_map: dict[tuple[tuple[str, int, int], tuple[str, int, int]], float] = {}
            for (k1, k2), v in pw_raw_dict.items():
                c1, sd1, sp1, _ = normalize_candidate_key(k1[0], k1[1], mode, uid)
                c2, sd2, sp2, _ = normalize_candidate_key(k2[0], k2[1], mode, uid)
                pk = ((c1, sd1, sp1), (c2, sd2, sp2))
                if pk in pw_map:
                    raise AssertionError(f"Pairwise TM key collision in {uid} [{mode}]: {pk}")
                pw_map[pk] = float(v)

            # Group by (condition, seed)
            grp_dict: dict[tuple[str, int], list[int]] = defaultdict(list)
            for cond, seed_i, samp_i in k_ref:
                grp_dict[(cond, seed_i)].append(samp_i)

            sorted_groups = sorted(grp_dict.keys())
            n_g = len(sorted_groups)
            if len(pw_map) != 25 * n_g:
                raise AssertionError(f"Expected {25 * n_g} directed pairwise TM entries in {uid} [{mode}], got {len(pw_map)}")

            # Verify extra references if present for this protein
            extra_maps: dict[str, dict[tuple[str, int, int], float]] = {}
            if p.other_references_mode_data:
                ref_names_sorted = sorted(p.other_references_mode_data.keys())
                for rname in ref_names_sorted:
                    st_r = p.other_references_mode_data[rname].get(mode)
                    if st_r is None:
                        raise AssertionError(f"Missing extra_ref {rname} mode {mode} for {uid}")
                    emap, eraw, etags = _build_source_map(
                        st_r.tm_score_per_input_and_subdir, mode, uid, f"extra_ref:{rname}", is_extra_ref=True
                    )
                    if set(emap.keys()) != k_ref:
                        raise AssertionError(f"Extra ref {rname} key mismatch in {uid} [{mode}]")
                    extra_maps[rname] = emap
                    if rname == ref_names_sorted[0]:
                        extra_ref_audit[f"{uid}_{mode}"] = {
                            "n_refs": len(ref_names_sorted),
                            "refs": ref_names_sorted,
                            "n_candidates_aligned": len(emap),
                            "subdir_prefix_tags": dict(etags),
                            "sample_raw_key": list(eraw.values())[0],
                            "sample_canonical_key": canonical_candidate_id(uid, mode, *list(eraw.keys())[0]),
                        }
                        # Verify afsample2 x_masking provenance: confirm protein does NOT have aa_masking/X_masking
                        if mode == "afsample2" and "x_masking" in etags:
                            extra_ref_audit[f"{uid}_{mode}"]["x_masking_provenance_verified"] = (
                                "aa_masking/X_masking" not in p.mode_data
                                and "afsample2" in p.mode_data
                                and len(emap) == len(k_ref)
                            )

                # Save representative sample mapping for extra_ref
                rk0 = ref_names_sorted[0]
                ck0 = (sorted_groups[0][0], sorted_groups[0][1], 0)
                _, eraw0, _ = _build_source_map(
                    p.other_references_mode_data[rk0][mode].tm_score_per_input_and_subdir,
                    mode,
                    uid,
                    f"extra_ref:{rk0}",
                    is_extra_ref=True,
                )
                mapping_samples.append(
                    {
                        "uniprot_id": uid,
                        "mode": mode,
                        "source": f"extra_ref:{rk0}",
                        "raw_file": eraw0[ck0][0],
                        "raw_subdir": eraw0[ck0][1],
                        "canonical_key": canonical_candidate_id(uid, mode, *ck0),
                    }
                )

            # Save representative mapping samples for first protein and P98194
            if p_idx == 0 or uid == "P98194":
                ck0 = (sorted_groups[0][0], sorted_groups[0][1], 0)
                for s_lbl, r_m in [("tm_ref1", tm1_raw), ("average_pLDDT", pl_raw), ("molprobity", mp_raw)]:
                    mapping_samples.append(
                        {
                            "uniprot_id": uid,
                            "mode": mode,
                            "source": s_lbl,
                            "raw_file": r_m[ck0][0],
                            "raw_subdir": r_m[ck0][1],
                            "canonical_key": canonical_candidate_id(uid, mode, *ck0),
                        }
                    )

            per_protein_counts[uid][mode] = n_g
            p_offsets[p_idx + 1] = p_offsets[p_idx] + n_g
            w_g = 1.0 / float(n_g)

            # Collect extra_ref arrays per group if present
            extra_arrs = {rname: np.empty((n_g, 5), dtype=np.float64) for rname in extra_maps}

            for local_g, (cond, seed_i) in enumerate(sorted_groups):
                samps = sorted(grp_dict[(cond, seed_i)])
                if samps != [0, 1, 2, 3, 4]:
                    raise AssertionError(f"Expected 5 distinct samples 0..4 in {uid} [{mode}] {(cond, seed_i)}, got {samps}")

                pl_v = np.empty(5, dtype=np.float64)
                pt_v = np.empty(5, dtype=np.float64)
                pa_v = np.empty(5, dtype=np.float64)
                mp_v = np.empty(5, dtype=np.float64)
                t1_v = np.empty(5, dtype=np.float64)
                t2_v = np.empty(5, dtype=np.float64)
                pw_m = np.empty((5, 5), dtype=np.float64)
                tie_v = np.empty(5, dtype=np.uint64)

                ckeys = [(cond, seed_i, s) for s in range(5)]
                for s in range(5):
                    ck = ckeys[s]
                    pl_v[s] = pl_map[ck]
                    pt_v[s] = pt_map[ck]
                    pa_v[s] = pa_map[ck]
                    mp_v[s] = mp_map[ck]
                    t1_v[s] = tm1_map[ck]
                    t2_v[s] = tm2_map[ck]
                    tie_v[s] = canonical_tie_priority(tie_seed, canonical_candidate_id(uid, mode, cond, seed_i, s))
                    for s2_i in range(5):
                        pw_m[s, s2_i] = pw_map[(ck, ckeys[s2_i])]
                    for rname, emap in extra_maps.items():
                        extra_arrs[rname][local_g, s] = emap[ck]

                if not (
                    np.isfinite(pl_v).all()
                    and np.isfinite(pt_v).all()
                    and np.isfinite(pa_v).all()
                    and np.isfinite(t1_v).all()
                    and np.isfinite(t2_v).all()
                    and np.isfinite(pw_m).all()
                ):
                    raise AssertionError(f"Non-finite values in {uid} [{mode}] {(cond, seed_i)}")
                if not np.isfinite(mp_v).all():
                    n_mp_nan += int(np.sum(~np.isfinite(mp_v)))

                asym = float(np.max(np.abs(pw_m - pw_m.T)))
                if asym > max_asym:
                    max_asym = asym
                off_diag = ~np.eye(5, dtype=bool)
                n_pw_gt_1 += int(np.sum(pw_m[off_diag] > 1.0))
                sym_m = 0.5 * (pw_m + pw_m.T)
                n_sym_gt_1 += int(np.sum(sym_m[off_diag] > 1.0))

                grp_prot_idx.append(p_idx)
                grp_conds.append(cond)
                grp_seeds.append(seed_i)
                grp_weights.append(w_g)
                pl_list.append(pl_v)
                pt_list.append(pt_v)
                pa_list.append(pa_v)
                mp_list.append(mp_v)
                t1_list.append(t1_v)
                t2_list.append(t2_v)
                pw_list.append(pw_m)
                tie_list.append(tie_v)

            for rname, earr in extra_arrs.items():
                extra_refs_payload[f"{uid}_{mode}_{rname}"] = earr
                if not np.isfinite(earr).all():
                    raise AssertionError(f"Non-finite extra ref {rname} in {uid} [{mode}]")

        n_groups_total = int(p_offsets[-1])
        if n_groups_total != EXPECTED_GROUP_COUNTS[mode]:
            raise AssertionError(f"Mode {mode}: expected {EXPECTED_GROUP_COUNTS[mode]} groups, got {n_groups_total}")

        raw_pw_arr = np.stack(pw_list, axis=0)
        sym_raw_arr = 0.5 * (raw_pw_arr + np.swapaxes(raw_pw_arr, 1, 2))
        d_raw_arr = 1.0 - sym_raw_arr
        for diag_i in range(5):
            d_raw_arr[:, diag_i, diag_i] = 0.0
        d_clip_arr = np.maximum(0.0, d_raw_arr)
        for diag_i in range(5):
            d_clip_arr[:, diag_i, diag_i] = 0.0

        w_arr = np.array(grp_weights, dtype=np.float64)
        if abs(float(np.sum(w_arr)) - 107.0) > 1e-10:
            raise AssertionError(f"Mode {mode}: total weight {np.sum(w_arr)} != 107.0")

        mode_data[mode] = {
            "uniprot_ids": uniprot_ids,
            "state_1_ids": state_1_ids,
            "state_2_ids": state_2_ids,
            "deposition_status1": dep1,
            "deposition_status2": dep2,
            "ref_tm_pair64": ref_tm_pair64,
            "protein_offsets": p_offsets,
            "protein_idx": np.array(grp_prot_idx, dtype=np.int32),
            "group_condition": np.array(grp_conds, dtype="<U32"),
            "group_seed": np.array(grp_seeds, dtype=np.int32),
            "group_weight": w_arr,
            "plddt64": np.stack(pl_list, axis=0),
            "ptm64": np.stack(pt_list, axis=0),
            "pae64": np.stack(pa_list, axis=0),
            "molprobity64": np.stack(mp_list, axis=0),
            "tm_ref1_64": np.stack(t1_list, axis=0),
            "tm_ref2_64": np.stack(t2_list, axis=0),
            "raw_pw_tm64": raw_pw_arr,
            "d_raw64": d_raw_arr,
            "d_clip64": d_clip_arr,
            "tie_priority": np.stack(tie_list, axis=0),
        }

        gp_counts = np.diff(p_offsets)
        mode_audits[mode] = {
            "n_proteins": n_prot,
            "n_groups": n_groups_total,
            "n_candidates": n_groups_total * 5,
            "groups_per_protein_min": int(np.min(gp_counts)),
            "groups_per_protein_max": int(np.max(gp_counts)),
            "candidates_per_protein_min": int(np.min(gp_counts) * 5),
            "candidates_per_protein_max": int(np.max(gp_counts) * 5),
            "total_weight_sum": round(float(np.sum(w_arr)), 10),
            "max_pairwise_tm_asymmetry": round(max_asym, 6),
            "offdiag_directed_pw_tm_gt_1_count": n_pw_gt_1,
            "offdiag_sym_pw_tm_gt_1_count": n_sym_gt_1,
            "molprobity_nan_count": n_mp_nan,
            "plddt_range": [float(np.min(mode_data[mode]["plddt64"])), float(np.max(mode_data[mode]["plddt64"]))],
            "ptm_range": [float(np.min(mode_data[mode]["ptm64"])), float(np.max(mode_data[mode]["ptm64"]))],
            "pae_range": [float(np.min(mode_data[mode]["pae64"])), float(np.max(mode_data[mode]["pae64"]))],
            "molprobity_range": [
                float(np.nanmin(mode_data[mode]["molprobity64"])),
                float(np.nanmax(mode_data[mode]["molprobity64"])),
            ],
            "extra_ref_alignment": extra_ref_audit,
        }

    # Build per-protein summary rows
    per_protein_rows = []
    for p_idx, p in enumerate(proteins):
        uid = str(p.uniprot_id)
        per_protein_rows.append(
            {
                "protein_idx": p_idx,
                "uniprot_id": uid,
                "state_1_id": str(p.state_1_id),
                "state_2_id": str(p.state_2_id),
                "ref_tm_12": round(float(p.reference_tm_score_to_each_other[0]), 5),
                "ref_tm_21": round(float(p.reference_tm_score_to_each_other[1]), 5),
                "tau": round(max(0.8, float(p.reference_tm_score_to_each_other[0]), float(p.reference_tm_score_to_each_other[1])), 5),
                "deposition_status1": str(p.deposition_status1),
                "deposition_status2": str(p.deposition_status2),
                "n_extra_refs": len(p.other_references_mode_data) if p.other_references_mode_data else 0,
                "vanilla_groups": per_protein_counts[uid]["vanilla"],
                "afsample2_groups": per_protein_counts[uid]["afsample2"],
                "msa_subsampling_groups": per_protein_counts[uid]["msa_subsampling"],
                "clustering_groups": per_protein_counts[uid]["clustering"],
                "clustering_candidates": per_protein_counts[uid]["clustering"] * 5,
            }
        )

    audit = {
        "total_groups_4modes": sum(mode_audits[m]["n_groups"] for m in MODES_ALL),
        "total_candidates_4modes": sum(mode_audits[m]["n_candidates"] for m in MODES_ALL),
        "anomalies": anomalies,
        "modes": mode_audits,
    }
    return mode_data, audit, extra_refs_payload, per_protein_rows, mapping_samples


def audit_structure_zip_dedup(zip_path: Path | None = None) -> tuple[dict[str, Any], list[dict]]:
    """Task 03 acceptance: Audit selected_structure_predictions (1).zip with exact SHA-256 content dedup."""
    zp = zip_path or (DOWNLOADS_DIR / "selected_structure_predictions (1).zip")
    prot_map = {
        "beta_phosphoglucomutase": "P71447",
        "calcium_transporting_ATPase": "P98194",
        "RNA_helicase": "Q9NR30",
    }
    with zipfile.ZipFile(zp, "r") as zf:
        files = [n for n in zf.namelist() if not n.endswith("/")]
        ext_counts = Counter()
        by_hash: dict[str, list[str]] = defaultdict(list)
        by_prot: dict[str, set[str]] = defaultdict(set)
        by_prot_files: Counter = Counter()
        for n in files:
            ext = Path(n).suffix.lower()
            ext_counts[ext] += 1
            h = hashlib.sha256(zf.read(n)).hexdigest()
            by_hash[h].append(n)
            parts = n.split("/")
            folder = parts[1] if len(parts) > 1 else "unknown"
            uid = prot_map.get(folder, folder)
            by_prot[uid].add(h)
            by_prot_files[uid] += 1

    dup_rows = []
    for h, paths in sorted(by_hash.items()):
        if len(paths) > 1:
            dup_rows.append({"sha256": h, "copy_count": len(paths), "paths": "; ".join(sorted(paths))})

    summary = {
        "zip_path": str(zp),
        "total_files": len(files),
        "cif_files": ext_counts[".cif"],
        "pdb_files": ext_counts[".pdb"],
        "other_files": len(files) - ext_counts[".cif"] - ext_counts[".pdb"],
        "unique_files_by_sha256": len(by_hash),
        "duplicate_extra_copies": len(files) - len(by_hash),
        "n_proteins_covered": len(by_prot),
        "per_protein": {
            uid: {"raw_files": by_prot_files[uid], "unique_sha256": len(by_prot[uid])}
            for uid in sorted(by_prot.keys())
        },
    }
    assert summary["cif_files"] == 744, f"Expected 744 CIF, got {summary['cif_files']}"
    assert summary["pdb_files"] == 120, f"Expected 120 PDB, got {summary['pdb_files']}"
    assert summary["unique_files_by_sha256"] == 808, f"Expected 808 unique, got {summary['unique_files_by_sha256']}"
    assert summary["n_proteins_covered"] == 3, f"Expected 3 proteins, got {summary['n_proteins_covered']}"
    return summary, dup_rows
