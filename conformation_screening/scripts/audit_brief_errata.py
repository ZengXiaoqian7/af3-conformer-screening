#!/usr/bin/env python3
"""Section 1: Freeze second-round analysis config, produce Round-1 brief errata table,
and independently verify all 4-mode cached datasets, keys, weights, components, and Y <= G.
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

from src.runtime import PROJECT_ROOT, configure_runtime_limits, current_peak_rss_mb
from src.schema_unpack import EXPECTED_GROUP_COUNTS, MODES_ALL

OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
LOG_DIR = OUT_ROOT / "logs"
OOF_DIR = OUT_ROOT / "oof"
HOM_DIR = OUT_ROOT / "homology"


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


def main() -> None:
    t0 = time.time()
    configure_runtime_limits(blas_threads=1, max_workers=4)

    for d in (TBL_DIR, LOG_DIR, OOF_DIR, HOM_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Freeze second-round analysis configuration (before running any new analyses)
    bs_config = {
        "study_phase": "第二轮数值研究（已审阅首轮结果后的探索性复核；所有对照方向、预算点与种子先于本轮计算冻结）",
        "project_root": str(PROJECT_ROOT),
        "conformation_screening_root": str(CS_ROOT),
        "output_root": str(OUT_ROOT),
        "reused_validated_caches": [
            "results/cache/mode_{mode}_float64.npz",
            "results/cache/features_{mode}_float32.npz",
            "results/cache/schedule_{mode}_int32.npz",
            "results/cache/oof_scores_{mode}_float64.npz",
            "results/cache/frozen_source_models.pkl",
            "results/cache/extra_refs_float64.npz",
            "results/cache/p71447_pymol_raw.json",
        ],
        "modes": list(MODES_ALL),
        "deferred_tasks": {
            "task_13_model_capacity_ladder": "暂缓；保留既有 DeepSets_ens3 作为对照",
            "task_16_external_continuous_tm_rmsd": "暂缓",
            "formal_plots_report_pptx_packaging": "本轮严格禁止；简报交付后暂停等待 Codex 独立审阅与授权",
        },
        "budget_crossing_protocol": {
            "within_fold_equal_quota_k_per_fold": list(range(0, 22)),
            "within_fold_equal_quota_K_grid": [5 * k for k in range(0, 22)],
            "full_review_endpoint_K": 107,
            "focus_K_bootstrap": [10, 20, 35, 50, 70],
            "interaction_and_cross_budget_K": [20, 50],
            "primary_contrasts": [
                "Delta(K) = H(Sf, far, K) - H(S5, r5, K) = D(K) - A(K)",
                "CrossBudget_Delta50_minus_Delta20 = Delta(50) - Delta(20) computed inside each bootstrap draw",
                "Selection_C_minus_A = H(S5, far, K) - H(S5, r5, K)",
                "Selection_D_minus_B = H(Sf, far, K) - H(Sf, r5, K)",
                "Ranking_B_minus_A = H(Sf, r5, K) - H(S5, r5, K)",
                "Ranking_D_minus_C = H(Sf, far, K) - H(S5, far, K)",
                "Interaction_I = (D - B) - (C - A) = (D - C) - (B - A)",
                "TwoPathAvg_Selection = 0.5 * ((C - A) + (D - B))",
                "TwoPathAvg_Ranking = 0.5 * ((B - A) + (D - C))",
            ],
            "global_oof_K_range": [0, 107],
            "simulation_rounds_total": 10000,
            "bootstrap_primary_B": 10000,
            "bootstrap_reference_B": 2000,
            "bootstrap_seed": 27182,
            "bootstrap_rounds_subset_primary": [0, 1000],
            "bootstrap_rounds_subset_check": [5000, 6000],
            "cv_primary_seed": 2026,
            "cv_alt_seed": 2027,
            "sensitivity_deltas": [0.0, 0.02, 0.05],
            "selection_tie_seeds": [20261213, 20261214, 20261215, 20261216, 20261217],
            "budget_tie_seed": 13344,
        },
        "nested_geometry_lr_protocol": {
            "base_conf_features": "X_conf (15 dims: r1..r5 ordered strictly by average pLDDT -> pLDDT/100, pTM, PAE/30)",
            "levels": [
                {"level": "L0_conf_0dist", "n_pairs": 0, "n_features": 15, "added_distances": []},
                {"level": "L1_conf_D5_1dist", "n_pairs": 1, "n_features": 16, "added_distances": ["D_r1_r5"]},
                {
                    "level": "L2_conf_4anchor",
                    "n_pairs": 4,
                    "n_features": 19,
                    "added_distances": ["D_r1_r2", "D_r1_r3", "D_r1_r4", "D_r1_r5"],
                },
                {
                    "level": "L3_conf_10all",
                    "n_pairs": 10,
                    "n_features": 25,
                    "added_distances": [
                        "D_r1_r2", "D_r1_r3", "D_r1_r4", "D_r1_r5",
                        "D_r2_r3", "D_r2_r4", "D_r2_r5",
                        "D_r3_r4", "D_r3_r5", "D_r4_r5",
                    ],
                },
            ],
            "targets": ["Y_r5_d000", "Y_far_clip_d000"],
            "c_grid": [0.05, 0.2, 1.0, 5.0],
            "n_inner_splits": 4,
        },
        "ability_and_calibration_protocol": {
            "perm_n_repeats": 200,
            "perm_seed": 54321,
            "perm_budgets_K": [20, 50],
            "within_protein_auroc_min_counts": [1, 5, 10],
            "calibration_bins": [[0.0, 0.05], [0.05, 0.10], [0.10, 0.20], [0.20, 0.35], [0.35, 0.50], [0.50, 0.70], [0.70, 1.000001]],
            "focus_direction_bin": {"direction": "afsample2->clustering", "bin": "[0.35,0.50)"},
        },
        "homology_isolation_protocol": {
            "alignment_algorithm": "Exact affine-gap local Smith-Waterman (BLOSUM62, gap_open=11, gap_extend=1); plus global Needleman-Wunsch sensitivity",
            "identity_denominator": "n_ident / n_aligned_columns (including internal gaps inside the alignment)",
            "bidirectional_coverage_min": 0.80,
            "primary_identity_threshold": 0.30,
            "sensitivity_identity_threshold": 0.40,
            "clustering_rule": "Single-linkage connected components on homology edges unioned with shared-PDB edges (107 -> 103)",
            "outer_folds": 5,
            "outer_fold_seed": 2026,
            "outer_fold_alt_seed": 2027,
        },
        "risk_terminology": {
            "G0_and_low_pTM_label": "未覆盖指定双态且第二候选低置信度 (G=0 ∩ pTM(c2)<0.5)",
            "forbidden_overclaims": ["折叠失败", "垃圾结构"],
        },
    }
    cfg_path = CS_ROOT / "configs" / "budget_screening_config.json"
    cfg_path.write_text(json.dumps(bs_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Construct Round-1 brief errata table (separate from legacy 02_errata_comparison.csv)
    # Read exact numbers from Round-1 09_post_budget_selection_risk.csv and 14_extra_states_single_candidate.csv
    risk_rows = {}
    with (CS_ROOT / "results" / "tables" / "09_post_budget_selection_risk.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            risk_rows[(r["mode"], r["strategy"])] = r
    ddx_rows = {}
    with (CS_ROOT / "results" / "tables" / "14_extra_states_single_candidate.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["uniprot_id"] == "Q9NR30":
                ddx_rows[r["mode"]] = r

    lr_conf_af = float(risk_rows[("afsample2", "LR_X_conf (r1+r5)")]["expected_G0_and_low_pTM_per_20"])
    lr_cg_af = float(risk_rows[("afsample2", "LR_X_conf_geom (r1+r5)")]["expected_G0_and_low_pTM_per_20"])
    dfar_af = float(risk_rows[("afsample2", "D_far (r1+far)")]["expected_G0_and_low_pTM_per_20"])
    lrall_af = float(risk_rows[("afsample2", "LR_all5 (r1+far)")]["expected_G0_and_low_pTM_per_20"])
    ds_af = float(risk_rows[("afsample2", "DeepSets_ens3 (r1+far)")]["expected_G0_and_low_pTM_per_20"])

    brief_errata = [
        {
            "erratum_id": "B01",
            "category": "任务编号与内容误述",
            "old_location": "conformation_screening/brief.md 第六节第 4 条（及对应回复）",
            "old_statement": "称任务 12 为“解锁 r1 / 5×4 上界”、任务 13 为“四采样模式同库比较”。",
            "evidence_table_and_filter": "TODO_构象覆盖与复核优先级.md L182–188（三、有限预算决策与泛化能力）",
            "correction": "按原 TODO，任务 12 为“按序列同源关系再隔离”，任务 13 为“精简模型容量对照（Deep Sets vs 轻量注意力 vs 边偏置模型）”。",
            "impact": "影响未完成项边界与本轮任务安排；本轮按正确编号补做任务 12（序列同源隔离），任务 13 暂缓并保留既有 DeepSets_ens3 对照。",
        },
        {
            "erratum_id": "B02",
            "category": "对齐依赖范围误标",
            "old_location": "conformation_screening/brief.md 第四节正文",
            "old_statement": "称“无叠合 LR(X_conf+X_geom) 迁移同样全部稳定领先 gap·Q_5”。",
            "evidence_table_and_filter": "src/features.py L48–52, L160–169；11_cross_mode_joint_generalization.csv（selection_target=r1+r5, model=transfer_LR_conf_geom_r5）",
            "correction": "LR(X_conf+X_geom) 显式输入五候选间的全部 10 对距离（需 10N 次候选间比对），并非无叠合模型；整条流程完全无需候选间比对的监督模型仅有固定选 r1+r5 的 LR(X_conf)（及零参数规则 gap、gap×Q_5）。",
            "impact": "区分“固定复核 r1+r5”与“整条流程无需候选间比对”；本轮第 3 节以四级嵌套 LR（0/1/4/10 对距离）并附理论候选对核算表彻底厘清。",
        },
        {
            "erratum_id": "B03",
            "category": "风险降幅归因混淆与措辞过度",
            "old_location": "conformation_screening/brief.md 第二节 L27（“单态失败折叠”）、第六节第 1 条 L76 及首轮汇报",
            "old_statement": "将“低质量席数压低 85%–99%”并列归于几何增量附近，并在第二节 L27 将 G=0 富集写作“单态失败折叠”（及首轮汇报称“垃圾结构/折叠失败”）。",
            "evidence_table_and_filter": (
                f"results/tables/09_post_budget_selection_risk.csv（total_slots=20）："
                f"afsample2 中 D_far={dfar_af:.4f} vs LR_all5={lrall_af:.4f}/DeepSets={ds_af:.4f} 降幅来自完整监督模型对比简单规则；"
                f"而在同标签 Y_r5 下，LR(X_conf)={lr_conf_af:.4f} → LR(X_conf+X_geom)={lr_cg_af:.4f} 并未减少反略升 +0.0227 席。"
            ),
            "correction": "撤回把 85%–99% 降幅归给纯几何增量的表述；严格分开比较“完整监督模型 vs 简单规则”与“同标签 LR(X_conf) vs LR(X_conf+X_geom)”；每 K 席分开报 G=0、pTM(c2)<0.5 及其交集，交集统一命名为“未覆盖指定双态且第二候选低置信度”，不据此判定折叠失败。",
            "impact": "消除方法归因混淆与结构生物学过度解读；新简报与全部新表按严谨术语和分项口径输出。",
        },
        {
            "erratum_id": "B04",
            "category": "模式作用域遗漏",
            "old_location": "conformation_screening/brief.md 第六节第 2 条及首轮汇报",
            "old_statement": "笼统称“DDX21 单候选 100% 命中 6L5N 但组级 H=0”，未限定 100% 的模式范围。",
            "evidence_table_and_filter": (
                f"results/tables/14_extra_states_single_candidate.csv（uniprot_id=Q9NR30, max(t1,t2)<=0.8）："
                f"vanilla={ddx_rows['vanilla']['n_union_any_extra_gt_0p9']}/{ddx_rows['vanilla']['n_max_t1_t2_le_0p8']} (100.0%), "
                f"afsample2={ddx_rows['afsample2']['n_union_any_extra_gt_0p9']}/{ddx_rows['afsample2']['n_max_t1_t2_le_0p8']} (64.1%), "
                f"msa_subsampling={ddx_rows['msa_subsampling']['n_union_any_extra_gt_0p9']}/{ddx_rows['msa_subsampling']['n_max_t1_t2_le_0p8']} (92.5%), "
                f"clustering={ddx_rows['clustering']['n_union_any_extra_gt_0p9']}/{ddx_rows['clustering']['n_max_t1_t2_le_0p8']} (73.9%)。"
            ),
            "correction": "明确限定“100%（1000/1000）”仅限默认模式 vanilla；扰动三模式为 64.1%–92.5%，而组级 H=0 在全部四模式与两阈值下均成立。",
            "impact": "避免将默认模式比例外推至全部四种采样模式。",
        },
        {
            "erratum_id": "B05",
            "category": "生物实体中文名规范补充与勘误来源纠偏",
            "old_location": "第二轮初版 brief_errata_audit 误引（经独立核查，conformation_screening/brief.md 第五节仅写作 P71447，并未出现“磷酸丝氨酸磷酸酶”）",
            "old_statement": "第二轮初版勘误表误称 brief.md 将 P71447 写作“磷酸丝氨酸磷酸酶”。",
            "evidence_table_and_filter": "conformation_screening/brief.md L64（原文仅写作 P71447）；selected_structure_predictions (1).zip 目录名 beta_phosphoglucomutase；UniProt P71447 (PGMB_LACLA)",
            "correction": "撤回对 brief.md 存在“磷酸丝氨酸磷酸酶”笔误的不实归因；同时统一规范 P71447 中文实体名称为乳酸乳球菌（Lactococcus lactis）的 β-磷酸葡萄糖变位酶（β-phosphoglucomutase, β-PGM, pgmB）。",
            "impact": "确保勘误表全部引用可逐行溯源至真实文件，不影响已完成的 PyMOL 几何与 SASA 数值（基于 2WFA/2WF5 真实坐标与 Gln54 核对）。",
        },
        {
            "erratum_id": "B06",
            "category": "第二轮独立验收纠错（DeepSets 理论比对对数与 RCSB 链解析）",
            "old_location": "第二轮初版 theoretical_alignment_budget_table.csv、run_homology_isolation.py L284 及初版简报",
            "old_statement": "①将 DeepSets_ens3 理论候选对数误计为 10N=1,070；②RCSB 链查找优先 auth_asym_id 导致 5 条冲突链误取非目标实体且未显式隔离 Q72J05。",
            "evidence_table_and_filter": "src/features.py L240–248 & src/models_set.py L69（DeepSets 前向传播仅用 node_X 含 r1/far 相关 4+3=7 对，未用 edge_E）；RCSB GraphQL 实核（6WFQ_A/3PUW_A/6rlo_C/7dyr_A/7dyr_B 及 Q72J05 5MKK_B/6RAJ_B）",
            "correction": "①将 DeepSets_ens3 理论唯一无序候选对修正为 7N=749（并增加 3 对未使用 rest3 内部距离屏蔽不变性自动测试）；②改用实体类型与 UniProt 感知的 auth/label 链解析规则，单列 12 个异常目标审计表并核查前后连通分量与折表影响。",
            "impact": "不改变已验证的主实验模型预测，但显著提升信息效率核算、同源序列映射与自动验收的准确性。",
        },
    ]

    write_csv(TBL_DIR / "brief_errata_audit.csv", brief_errata)
    md_lines = [
        "# 首轮数据简报（`brief.md`）勘误与口径校正表",
        "",
        "| 编号 | 类别 | 旧说法位置 | 旧说法 | 证据表与筛选条件 | 更正 | 影响 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in brief_errata:
        md_lines.append(
            f"| {r['erratum_id']} | {r['category']} | {r['old_location']} | {r['old_statement']} | "
            f"{r['evidence_table_and_filter']} | {r['correction']} | {r['impact']} |"
        )
    (TBL_DIR / "brief_errata_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. Independently verify cached datasets, keys, components, weights, and Y <= G across all 4 modes
    integrity_rows = []
    total_groups = 0
    for mode in MODES_ALL:
        d = np.load(CS_ROOT / "results" / "cache" / f"mode_{mode}_float64.npz", allow_pickle=False)
        n_g = len(d["protein_idx"])
        total_groups += n_g
        assert n_g == EXPECTED_GROUP_COUNTS[mode], f"Group count mismatch in {mode}: {n_g}"

        uids = d["uniprot_ids"]
        assert len(uids) == 107, f"Expected 107 proteins, got {len(uids)}"
        comp_ids = d["component_id_per_prot"]
        n_comps = len(np.unique(comp_ids))
        assert n_comps == 103, f"Expected 103 components, got {n_comps}"

        # Primary key uniqueness check: (protein_idx, group_condition, group_seed)
        keys = set(zip(d["protein_idx"].tolist(), d["group_condition"].tolist(), d["group_seed"].tolist()))
        assert len(keys) == n_g, f"Duplicate primary keys in {mode}: {n_g - len(keys)}"

        # Equal protein weight check
        w = d["group_weight"]
        w_sum = float(np.sum(w))
        assert abs(w_sum - 107.0) < 1e-9, f"Weight sum {w_sum} != 107"
        offs = d["protein_offsets"]
        per_p_w = [float(np.sum(w[offs[i] : offs[i + 1]])) for i in range(107)]
        max_w_err = max(abs(x - 1.0) for x in per_p_w)
        assert max_w_err < 1e-12, f"Per-protein weight error {max_w_err}"

        # Check Y <= G across all 3 deltas and both selection targets (r5, far_clip, far_raw)
        y_le_g_violations = 0
        for tag in ("d000", "d002", "d005"):
            g_arr = d[f"G_{tag}"]
            for yk in (f"Y_r5_{tag}", f"Y_far_clip_{tag}", f"Y_far_raw_{tag}"):
                y_arr = d[yk]
                viol = int(np.sum(y_arr > g_arr))
                y_le_g_violations += viol
        assert y_le_g_violations == 0, f"Y > G violation in {mode}: {y_le_g_violations}"

        # Check clipped distance non-negativity & zero diagonal & float64 dtype
        d_clip = d["d_clip64"]
        assert d_clip.dtype == np.float64
        assert float(np.min(d_clip)) >= 0.0
        diag_max = float(np.max(np.abs(np.diagonal(d_clip, axis1=1, axis2=2))))
        assert diag_max == 0.0

        # Check outer fold isolation (no component split across folds)
        fold_prim = d["fold_primary_per_prot"]
        fold_alt = d["fold_alt_per_prot"]
        for fname, fvec in (("primary_2026", fold_prim), ("alt_2027", fold_alt)):
            comp_to_folds: dict[int, set[int]] = {}
            for pi in range(107):
                comp_to_folds.setdefault(int(comp_ids[pi]), set()).add(int(fvec[pi]))
            bad = [c for c, fs in comp_to_folds.items() if len(fs) > 1]
            assert not bad, f"Component split across {fname} folds: {bad}"

        integrity_rows.append(
            {
                "mode": mode,
                "n_proteins": len(uids),
                "n_components": n_comps,
                "n_groups": n_g,
                "n_candidates": n_g * 5,
                "n_unique_primary_keys": len(keys),
                "weight_sum": round(w_sum, 9),
                "max_per_protein_weight_err": f"{max_w_err:.2e}",
                "W_G_d000": round(float(np.sum(w * d["G_d000"])), 6),
                "W_Y5_d000": round(float(np.sum(w * d["Y_r5_d000"])), 6),
                "W_Yf_d000": round(float(np.sum(w * d["Y_far_clip_d000"])), 6),
                "Y_gt_G_violations_all_deltas": y_le_g_violations,
                "d_clip_min": float(np.min(d_clip)),
                "d_clip_diag_max": diag_max,
                "fold_isolation_primary_alt": "PASS",
            }
        )

    assert total_groups == 109570, f"Total groups {total_groups} != 109570"
    write_csv(TBL_DIR / "protocol_cache_integrity_audit.csv", integrity_rows)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_bs_log(
        "audit_brief_errata.py",
        f"{sys.executable} scripts/audit_brief_errata.py",
        elapsed,
        peak_mb,
        note=f"{len(brief_errata)} errata entries documented (B01-B06); {total_groups} groups across 4 modes verified 0 violations.",
    )
    print(f"Section 1 audit done in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB | total_groups={total_groups} | errata={len(brief_errata)}")


if __name__ == "__main__":
    main()
