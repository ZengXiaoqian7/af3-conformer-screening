#!/usr/bin/env python3
"""Tasks 03 & 04:
- Unified 4-mode canonical unpacking with zero-collision & 25-element directed matrix assertions.
- Structure zip SHA-256 content-deduplication audit (744 CIF + 120 PDB -> 808 unique, 3 proteins).
- Shared-PDB connected components (107 -> 103: 4 doubletons + 99 singletons) & unlabeled 5-fold splits.
- Negative distance / clipping audit (M<0, M=0, M>0, D_raw vs D_clip, uniform tie expectation,
  feature zeroing, selection changes, Y flips).
- Saves float64 master cache per mode + extra_refs cache in results/cache/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import append_run_log, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import (
    MODES_ALL,
    audit_structure_zip_dedup,
    load_raw_proteins,
    unpack_all_four_modes,
)
from src.components_and_distances import (
    assign_unlabeled_component_5folds,
    build_shared_pdb_components,
    compute_rank_orders_and_far,
    evaluate_pair_y,
    evaluate_states_vectorized,
    evaluate_uniform_tie_y,
)


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    cfg = json.loads((CS_ROOT / "configs" / "protocol_config.json").read_text(encoding="utf-8"))
    tie_seed = int(cfg["protocol"]["tie_break_primary_seed"])
    outer_seed = int(cfg["protocol"]["cv_outer_seed"])
    alt_seed = int(cfg["protocol"]["cv_alt_seed"])
    deltas = tuple(float(d) for d in cfg["protocol"]["sensitivity_deltas"])

    cfg_dir = CS_ROOT / "configs"
    tbl_dir = CS_ROOT / "results" / "tables"
    cache_dir = CS_ROOT / "results" / "cache"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load read-only pickle once
    proteins = load_raw_proteins()
    comp_info = build_shared_pdb_components(proteins)
    fold_primary = assign_unlabeled_component_5folds(comp_info, seed=outer_seed)
    fold_alt = assign_unlabeled_component_5folds(comp_info, seed=alt_seed)

    # 2. Unpack all 4 modes
    mode_data, unpack_audit, extra_refs_payload, per_prot_rows, mapping_samples = unpack_all_four_modes(
        proteins, tie_seed=tie_seed
    )
    struct_zip_audit, struct_zip_dups = audit_structure_zip_dedup()
    unpack_peak_rss_mb = current_peak_rss_mb()

    # Save Task 03 outputs
    field_dict_rows = [
        {"field": "uniprot_id", "source": "protein_data.pkl", "scope": "protein (107)", "dtype": "str", "role": "ID/grouping only (forbidden in features)"},
        {"field": "state_1_id / state_2_id", "source": "protein_data.pkl", "scope": "protein (107)", "dtype": "str", "role": "Reference PDB+chain & component linking (forbidden in features)"},
        {"field": "reference_tm_score_to_each_other", "source": "protein_data.pkl", "scope": "protein (107 x 2)", "dtype": "float64", "role": "Bidirectional t12, t21 for tau=max(0.8,t12,t21) (forbidden in features)"},
        {"field": "average_pLDDT", "source": "confidence_scores", "scope": "candidate (547,850)", "dtype": "float64->float32", "role": "Rank r1..r5 & model input"},
        {"field": "pTM", "source": "confidence_scores", "scope": "candidate (547,850)", "dtype": "float64->float32", "role": "Quality weight Q & model input"},
        {"field": "average_PAE", "source": "confidence_scores", "scope": "candidate (547,850)", "dtype": "float64->float32", "role": "Model input"},
        {"field": "molprobity", "source": "molprobity_scores", "scope": "candidate (547,850)", "dtype": "float64", "role": "Task 09 local stereochemical diagnostic only (not in models)"},
        {"field": "prediction_pairwise_tm_scores", "source": "protein_data.pkl", "scope": "group (109,570 x 5 x 5)", "dtype": "float64", "role": "Directed 25-element intra-group TM matrix -> D_raw & D_clip"},
        {"field": "tm_ref1 / tm_ref2", "source": "mode_data StateStats", "scope": "candidate (547,850)", "dtype": "float64", "role": "Ground-truth labels G, Y (strictly isolated from deployment/features)"},
        {"field": "other_references_mode_data", "source": "protein_data.pkl", "scope": "P98194 (9 refs) & Q9NR30 (3 refs)", "dtype": "float64", "role": "Task 14 extra-state evaluation sensitivity only"},
    ]
    with (tbl_dir / "03_field_dictionary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(field_dict_rows[0].keys()))
        w.writeheader()
        w.writerows(field_dict_rows)

    with (tbl_dir / "03_per_protein_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prot_rows[0].keys()))
        w.writeheader()
        w.writerows(per_prot_rows)

    with (tbl_dir / "03_key_mapping_samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping_samples[0].keys()))
        w.writeheader()
        w.writerows(mapping_samples)

    with (tbl_dir / "03_unpack_anomalies.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "uniprot_id", "source", "anomaly_type", "detail"])
        w.writeheader()
        if unpack_audit["anomalies"]:
            w.writerows(unpack_audit["anomalies"])

    (tbl_dir / "03_key_mapping_audit.json").write_text(
        json.dumps({"unpack_audit": unpack_audit, "structure_zip_audit": struct_zip_audit}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (tbl_dir / "03_structure_zip_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sha256", "copy_count", "paths"])
        w.writeheader()
        w.writerows(struct_zip_dups)

    # 3. Task 04: Component mapping & fold tables + distance clipping / tie audit
    comp_map_rows = []
    fold_rows = []
    comp_ids = comp_info["component_id_per_prot"]
    comp_sizes = comp_info["component_size_per_prot"]

    # First evaluate states & rankings for all 4 modes
    dist_audit_rows = []
    fold_pos_rows = []
    per_mode_stats_by_prot: dict[str, dict[str, np.ndarray]] = {}

    for mode in MODES_ALL:
        md = mode_data[mode]
        p_idx_arr = md["protein_idx"]
        w_arr = md["group_weight"]
        res_clip = compute_rank_orders_and_far(md["plddt64"], md["d_clip64"], md["tie_priority"])
        res_raw = compute_rank_orders_and_far(md["plddt64"], md["d_raw64"], md["tie_priority"])

        # Assert rank_order is identical regardless of distance matrix
        if not np.array_equal(res_clip["rank_order"], res_raw["rank_order"]):
            raise AssertionError("pLDDT rank_order mismatch!")

        rank_order = res_clip["rank_order"]
        r1 = rank_order[:, 0]
        r2 = rank_order[:, 1]
        r3 = rank_order[:, 2]
        r4 = rank_order[:, 3]
        r5 = rank_order[:, 4]
        far_clip = res_clip["far_idx"]
        far_raw = res_raw["far_idx"]

        md["rank_order"] = rank_order
        md["far_idx_clip"] = far_clip
        md["far_idx_raw"] = far_raw
        md["M_raw"] = res_raw["max_d"]
        md["M_clip"] = res_clip["max_d"]
        md["far_tie_count_clip"] = res_clip["tie_count"]
        md["far_tie_count_raw"] = res_raw["tie_count"]
        md["far_tie_mask_clip"] = res_clip["tie_mask"]
        md["far_tie_mask_raw"] = res_raw["tie_mask"]
        md["component_id_per_prot"] = comp_ids
        md["component_size_per_prot"] = comp_sizes
        md["fold_primary_per_prot"] = fold_primary
        md["fold_alt_per_prot"] = fold_alt

        for delta in deltas:
            d_tag = f"d{int(round(delta * 100)):03d}"
            state, g_lbl = evaluate_states_vectorized(
                md["tm_ref1_64"], md["tm_ref2_64"], md["ref_tm_pair64"], p_idx_arr, tm_min=0.8, delta=delta
            )
            y_far_clip = evaluate_pair_y(state, r1, far_clip)
            y_far_raw = evaluate_pair_y(state, r1, far_raw)
            y_r5 = evaluate_pair_y(state, r1, r5)
            y_r2 = evaluate_pair_y(state, r1, r2)
            y_r3 = evaluate_pair_y(state, r1, r3)
            y_r4 = evaluate_pair_y(state, r1, r4)
            y_far_clip_unif = evaluate_uniform_tie_y(state, r1, res_clip["tie_mask"])
            y_far_raw_unif = evaluate_uniform_tie_y(state, r1, res_raw["tie_mask"])

            for nm, yy in [("far_clip", y_far_clip), ("far_raw", y_far_raw), ("r5", y_r5), ("r2", y_r2)]:
                if np.any(yy > g_lbl):
                    raise AssertionError(f"Y > G violated for {mode} {d_tag} {nm}")

            md[f"state_{d_tag}"] = state
            md[f"G_{d_tag}"] = g_lbl
            md[f"Y_far_clip_{d_tag}"] = y_far_clip
            md[f"Y_far_raw_{d_tag}"] = y_far_raw
            md[f"Y_r2_{d_tag}"] = y_r2
            md[f"Y_r3_{d_tag}"] = y_r3
            md[f"Y_r4_{d_tag}"] = y_r4
            md[f"Y_r5_{d_tag}"] = y_r5
            md[f"Y_far_clip_unif_{d_tag}"] = y_far_clip_unif
            md[f"Y_far_raw_unif_{d_tag}"] = y_far_raw_unif

        # Task 04 negative distance & clipping audit at delta=0.0
        state0 = md["state_d000"]
        g0 = md["G_d000"]
        y_fc = md["Y_far_clip_d000"]
        y_fr = md["Y_far_raw_d000"]
        y_fc_u = md["Y_far_clip_unif_d000"]
        y_fr_u = md["Y_far_raw_unif_d000"]

        m_raw = res_raw["max_d"]
        mask_lt0 = m_raw < 0.0
        mask_eq0 = m_raw == 0.0
        mask_le0 = m_raw <= 0.0
        mask_gt0 = m_raw > 0.0
        orig_4tie_in_le0 = mask_le0 & (res_raw["tie_count"] == 4)
        g1_in_le0 = mask_le0 & (g0 == 1)

        # Among M<=0, can switching the 2nd candidate change Y? (i.e., r1 is classified AND G=1 -> some other hits opposite state while another does not, OR check min!=max over 4 others)
        rows_all = np.arange(len(g0))
        s1_col = state0[rows_all, r1][:, None]
        other_hit_mat = (((s1_col == 1) & (state0 == 2)) | ((s1_col == 2) & (state0 == 1))).astype(np.int8)
        # Mask out r1 itself
        for g_i in range(len(g0)):
            other_hit_mat[g_i, r1[g_i]] = -1
        # A group has Y changeable by 2nd candidate iff among the 4 others, at least one hits and at least one misses
        n_oth_hits = np.sum(other_hit_mat == 1, axis=1)
        y_changeable_in_le0 = mask_le0 & (n_oth_hits > 0) & (n_oth_hits < 4)

        # Check fraction of off-diagonal distances zeroed by clipping (raw < 0) and rest3_closer_to_c2_frac == 0 on M<=0
        off_d_raw = md["d_raw64"][:, ~np.eye(5, dtype=bool)]
        frac_offdiag_neg = float(np.mean(off_d_raw < 0.0))
        frac_offdiag_zero_after_clip = float(np.mean(md["d_clip64"][:, ~np.eye(5, dtype=bool)] == 0.0))
        # Check rest3_closer_to_c2_frac on M<=0 (with strict < criterion)
        n_closer_nonzero_on_le0 = 0
        d_clip = md["d_clip64"]
        for g_i in np.where(mask_le0)[0]:
            c1_i, c2_i = int(r1[g_i]), int(far_clip[g_i])
            rest = [k for k in range(5) if k != c1_i and k != c2_i]
            # Under M<=0, d_clip[c1, k] == 0 for all k, so d_clip[c2, k] < d_clip[c1, k] (i.e. < 0) is ALWAYS False!
            if any(d_clip[g_i, c2_i, k] < d_clip[g_i, c1_i, k] for k in rest):
                n_closer_nonzero_on_le0 += 1
        if n_closer_nonzero_on_le0 != 0:
            raise AssertionError("rest3_closer_to_c2_frac must be 0 under M<=0 with D_clip >= 0!")

        # Check how many M<=0 groups still have positive internal distance among the other 4 candidates
        pos_internal_in_le0 = 0
        for g_i in np.where(mask_le0)[0]:
            c1_i = int(r1[g_i])
            oth = [k for k in range(5) if k != c1_i]
            sub = d_clip[g_i][np.ix_(oth, oth)]
            if np.any(sub > 0.0):
                pos_internal_in_le0 += 1

        dist_audit_rows.append(
            {
                "mode": mode,
                "n_groups": len(g0),
                "M_lt_0_count": int(np.sum(mask_lt0)),
                "M_eq_0_count": int(np.sum(mask_eq0)),
                "M_le_0_allzero_4tie_count": int(np.sum(mask_le0)),
                "M_gt_0_count": int(np.sum(mask_gt0)),
                "M_le_0_weight": round(float(np.sum(w_arr[mask_le0])), 4),
                "M_gt_0_weight": round(float(np.sum(w_arr[mask_gt0])), 4),
                "M_le_0_already_4tie_raw": int(np.sum(orig_4tie_in_le0)),
                "M_le_0_with_G1": int(np.sum(g1_in_le0)),
                "M_le_0_Y_changeable": int(np.sum(y_changeable_in_le0)),
                "M_le_0_has_positive_other4_internal_dist": pos_internal_in_le0,
                "M_le_0_unif_expected_Y_hits_raw_count": round(float(np.sum(y_fc_u[mask_le0])), 4),
                "M_le_0_seeded_Y_hits_clip_raw_count": int(np.sum(y_fc[mask_le0])),
                "M_le_0_seeded_Y_hits_raw_raw_count": int(np.sum(y_fr[mask_le0])),
                "far_selection_changed_clip_vs_raw": int(np.sum(far_clip != far_raw)),
                "far_selection_changed_weight": round(float(np.sum(w_arr[far_clip != far_raw])), 4),
                "Y_flipped_clip_vs_raw": int(np.sum(y_fc != y_fr)),
                "Y_clip_minus_raw_raw_count": int(np.sum(y_fc)) - int(np.sum(y_fr)),
                "Y_clip_minus_raw_weight": round(float(np.sum(w_arr * (y_fc.astype(float) - y_fr.astype(float)))), 6),
                "Y_far_clip_total_weight": round(float(np.sum(w_arr * y_fc)), 6),
                "Y_far_raw_total_weight": round(float(np.sum(w_arr * y_fr)), 6),
                "Y_far_clip_unif_total_weight": round(float(np.sum(w_arr * y_fc_u)), 6),
                "Y_far_raw_unif_total_weight": round(float(np.sum(w_arr * y_fr_u)), 6),
                "M_gt_0_Y_far_clip_weight": round(float(np.sum(w_arr[mask_gt0] * y_fc[mask_gt0])), 6),
                "M_gt_0_G_weight": round(float(np.sum(w_arr[mask_gt0] * g0[mask_gt0])), 6),
                "frac_offdiag_D_raw_negative": round(frac_offdiag_neg, 6),
                "frac_offdiag_D_clip_zero": round(frac_offdiag_zero_after_clip, 6),
                "plddt_r1_tie_groups": int(np.sum(res_clip["plddt_r1_tie"])),
            }
        )

        # Per-protein stats for fold summaries
        p_g_cnt = np.zeros(107, dtype=np.int32)
        p_yfar_cnt = np.zeros(107, dtype=np.int32)
        p_yr5_cnt = np.zeros(107, dtype=np.int32)
        p_g_rate = np.zeros(107, dtype=np.float64)
        p_yfar_rate = np.zeros(107, dtype=np.float64)
        offs = md["protein_offsets"]
        for pi in range(107):
            sl = slice(offs[pi], offs[pi + 1])
            p_g_cnt[pi] = int(np.sum(g0[sl]))
            p_yfar_cnt[pi] = int(np.sum(y_fc[sl]))
            p_yr5_cnt[pi] = int(np.sum(md["Y_r5_d000"][sl]))
            p_g_rate[pi] = float(np.mean(g0[sl]))
            p_yfar_rate[pi] = float(np.mean(y_fc[sl]))
        per_mode_stats_by_prot[mode] = {
            "G_cnt": p_g_cnt,
            "Y_far_cnt": p_yfar_cnt,
            "Y_r5_cnt": p_yr5_cnt,
            "G_rate": p_g_rate,
            "Y_far_rate": p_yfar_rate,
        }

        for split_name, f_arr in [("primary_seed2026", fold_primary), ("alt_seed2027", fold_alt)]:
            for f_id in range(5):
                m_f = f_arr == f_id
                fold_pos_rows.append(
                    {
                        "split": split_name,
                        "mode": mode,
                        "fold_id": f_id,
                        "n_proteins": int(np.sum(m_f)),
                        "n_components": len(set(comp_ids[m_f].tolist())),
                        "n_doubleton_components": int(np.sum(comp_sizes[m_f] == 2) // 2),
                        "pos_proteins_G": int(np.sum(p_g_cnt[m_f] > 0)),
                        "pos_proteins_Y_far": int(np.sum(p_yfar_cnt[m_f] > 0)),
                        "pos_proteins_Y_r5": int(np.sum(p_yr5_cnt[m_f] > 0)),
                        "weight_G": round(float(np.sum(p_g_rate[m_f])), 4),
                        "weight_Y_far": round(float(np.sum(p_yfar_rate[m_f])), 4),
                    }
                )

        # Save per-mode float64 ground truth cache
        np.savez_compressed(cache_dir / f"mode_{mode}_float64.npz", **md)

    np.savez_compressed(cache_dir / "extra_refs_float64.npz", **extra_refs_payload)

    # Save component mapping & fold CSVs
    for pi, p in enumerate(proteins):
        uid = str(p.uniprot_id)
        cid = int(comp_ids[pi])
        members_str = ";".join(str(proteins[m].uniprot_id) for m in comp_info["component_members"][cid])
        comp_map_rows.append(
            {
                "protein_idx": pi,
                "uniprot_id": uid,
                "component_id": cid,
                "component_size": int(comp_sizes[pi]),
                "component_members": members_str,
                "state_1_id": str(p.state_1_id),
                "state_2_id": str(p.state_2_id),
                "pdb_4char_set": ";".join(sorted(comp_info["pidx_to_pdbs"][pi])),
            }
        )
        fold_rows.append(
            {
                "protein_idx": pi,
                "uniprot_id": uid,
                "component_id": cid,
                "component_size": int(comp_sizes[pi]),
                "fold_primary_2026": int(fold_primary[pi]),
                "fold_alt_2027": int(fold_alt[pi]),
                "state_1_id": str(p.state_1_id),
                "state_2_id": str(p.state_2_id),
                "deposition_status1": str(p.deposition_status1),
                "deposition_status2": str(p.deposition_status2),
                "vanilla_G_cnt": int(per_mode_stats_by_prot["vanilla"]["G_cnt"][pi]),
                "vanilla_Yfar_cnt": int(per_mode_stats_by_prot["vanilla"]["Y_far_cnt"][pi]),
                "afsample2_G_cnt": int(per_mode_stats_by_prot["afsample2"]["G_cnt"][pi]),
                "afsample2_Yfar_cnt": int(per_mode_stats_by_prot["afsample2"]["Y_far_cnt"][pi]),
                "msa_sub_G_cnt": int(per_mode_stats_by_prot["msa_subsampling"]["G_cnt"][pi]),
                "msa_sub_Yfar_cnt": int(per_mode_stats_by_prot["msa_subsampling"]["Y_far_cnt"][pi]),
                "clustering_G_cnt": int(per_mode_stats_by_prot["clustering"]["G_cnt"][pi]),
                "clustering_Yfar_cnt": int(per_mode_stats_by_prot["clustering"]["Y_far_cnt"][pi]),
            }
        )

    with (cfg_dir / "component_mapping_107_to_103.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_map_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_map_rows)

    with (cfg_dir / "component_folds_5cv.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)

    with (tbl_dir / "04_distance_clipping_and_ties_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dist_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(dist_audit_rows)

    with (tbl_dir / "04_fold_positive_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_pos_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_pos_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_03_04_unpack_and_components.py",
        f"{sys.executable} scripts/run_03_04_unpack_and_components.py",
        elapsed,
        peak_mb,
        {
            "unpack_peak_rss_mb": round(unpack_peak_rss_mb, 2),
            "total_groups": unpack_audit["total_groups_4modes"],
            "total_candidates": unpack_audit["total_candidates_4modes"],
            "n_components": comp_info["n_components"],
            "doubletons": comp_info["doubletons"],
        },
    )
    print(f"Tasks 03-04 completed in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB")
    print(f"Total groups: {unpack_audit['total_groups_4modes']} | Candidates: {unpack_audit['total_candidates_4modes']}")
    print(f"Components: {comp_info['n_components']} (4 doubletons: {comp_info['doubletons']})")
    for r in dist_audit_rows:
        print(
            f"  [{r['mode']:15s}] M<0={r['M_lt_0_count']:4d}, M=0={r['M_eq_0_count']:3d}, M<=0={r['M_le_0_allzero_4tie_count']:4d} "
            f"(orig4tie={r['M_le_0_already_4tie_raw']:4d}, G1={r['M_le_0_with_G1']:2d}, chg={r['M_le_0_Y_changeable']:2d}, "
            f"unifY={r['M_le_0_unif_expected_Y_hits_raw_count']:.2f}, seedClip={r['M_le_0_seeded_Y_hits_clip_raw_count']}, seedRaw={r['M_le_0_seeded_Y_hits_raw_raw_count']}) "
            f"| selChg={r['far_selection_changed_clip_vs_raw']}, Yflip={r['Y_flipped_clip_vs_raw']}"
        )


if __name__ == "__main__":
    main()
