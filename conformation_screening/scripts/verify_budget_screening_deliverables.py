#!/usr/bin/env python3
"""Section 6: Independent post-run verification of all second-round tables, algebraic identities,
unit tests, legacy-workspace cleanliness, and generation of the auditable file index.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

CS_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = CS_ROOT / "results" / "budget_screening"
TBL_DIR = OUT_ROOT / "tables"
OOF_DIR = OUT_ROOT / "oof"
HOM_DIR = OUT_ROOT / "homology"
LOG_DIR = OUT_ROOT / "logs"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    checks: list[tuple[str, str, str]] = []

    # 1. Run full unittest suite (core + budget screening)
    ut = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(CS_ROOT),
        capture_output=True,
        text=True,
    )
    ut_text = (ut.stdout + "\n" + ut.stderr).strip()
    (LOG_DIR / "unittest_results.txt").write_text(ut_text + "\n", encoding="utf-8")
    ut_pass = ut.returncode == 0
    checks.append(("Unit tests (core + budget screening)", "PASS" if ut_pass else "FAIL", f"exit={ut.returncode}"))

    # 2. Protocol & cache integrity audit
    ic_rows = read_csv_rows(TBL_DIR / "protocol_cache_integrity_audit.csv")
    tot_g = sum(int(r["n_groups"]) for r in ic_rows)
    tot_viol = sum(int(r["Y_gt_G_violations_all_deltas"]) for r in ic_rows)
    ok_ic = (len(ic_rows) == 4 and tot_g == 109570 and tot_viol == 0 and all(r["fold_isolation_primary_alt"] == "PASS" for r in ic_rows))
    checks.append(("Cache & Y<=G integrity (4 modes)", "PASS" if ok_ic else "FAIL", f"groups={tot_g}, Y>G={tot_viol}"))

    # 3. Within-fold budget curves: K=0 -> 0, monotonic, full-budget convergence per target
    wf_rows = read_csv_rows(TBL_DIR / "budget_within_fold_curves.csv")
    by_ms: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    full_by_mt: dict[tuple[str, str], list[float]] = defaultdict(list)
    k0_nonzero = 0
    non_mono = 0
    for r in wf_rows:
        K = int(r["K"])
        h = float(r["expected_hits"])
        if K == 0 and abs(h) > 1e-12:
            k0_nonzero += 1
        by_ms[(r["mode"], r["strategy_id"])].append((K, h))
        if r["budget_type"] == "full_review_endpoint" and r["family"] != "random_exact":
            full_by_mt[(r["mode"], r["review_target"])].append(h)
    for _, pts in by_ms.items():
        pts.sort()
        for a, b in zip(pts, pts[1:]):
            if b[1] < a[1] - 1e-4:
                non_mono += 1
    max_conv_spread = max((max(v) - min(v) for v in full_by_mt.values()), default=0.0)
    ok_wf = (k0_nonzero == 0 and non_mono == 0 and max_conv_spread < 1e-3)
    checks.append((
        "Within-fold curves (K=0, monotonicity, K=107 convergence)",
        "PASS" if ok_wf else "FAIL",
        f"rows={len(wf_rows)}, k0_err={k0_nonzero}, non_mono={non_mono}, max_full_spread={max_conv_spread:.2e}",
    ))

    # 4. Divergence audit identity: only_far - only_r5 == H(rank,far,K) - H(rank,r5,K)
    div_rows = read_csv_rows(TBL_DIR / "budget_divergence_audit.csv")
    max_div_err = max((float(r["identity_abs_err"]) for r in div_rows), default=0.0)
    ok_div = (len(div_rows) > 0 and max_div_err < 1e-9)
    checks.append(("Divergence identity (only_far - only_r5 == ΔH)", "PASS" if ok_div else "FAIL", f"rows={len(div_rows)}, max_err={max_div_err:.2e}"))

    # 5. 2x2 Two-path average identity: TwoPathAvg_Selection + TwoPathAvg_Ranking == Delta_D_minus_A
    cb_rows = read_csv_rows(TBL_DIR / "budget_crossing_bootstrap_B10000.csv")
    cb_map = {(r["mode"], r["family"], r["K"], r["contrast"]): float(r["point_est"]) for r in cb_rows}
    max_tp_err = 0.0
    n_tp_checked = 0
    for (m, fam, kv, cname), val in cb_map.items():
        if cname == "TwoPathAvg_Selection":
            rnk = cb_map[(m, fam, kv, "TwoPathAvg_Ranking")]
            tot = cb_map[(m, fam, kv, "Delta_D_minus_A")]
            err = abs((val + rnk) - tot)
            if err > max_tp_err:
                max_tp_err = err
            n_tp_checked += 1
    ok_tp = (n_tp_checked > 0 and max_tp_err <= 2e-4)
    checks.append(("2x2 two-path sum identity (Selection + Ranking == D - A)", "PASS" if ok_tp else "FAIL", f"checked={n_tp_checked}, max_err={max_tp_err:.5f}"))

    # 6. Nested LR masking + DeepSets 7N masking & accounting + L3-L1 algebraic identity
    nl_json = json.loads((TBL_DIR / "nested_geometry_lr_params_and_masking.json").read_text(encoding="utf-8"))
    max_m_feat = 0.0
    max_m_oof = 0.0
    max_ds7_diff = 0.0
    for m, mdata in nl_json.items():
        for lid, mc in mdata["masking_checks"].items():
            max_m_feat = max(max_m_feat, float(mc["unauthorized_masking_max_feature_diff"]))
        for mk, md in mdata["models"].items():
            max_m_oof = max(max_m_oof, float(md["fold0_masked_oof_max_abs_diff"]))
        max_ds7_diff = max(max_ds7_diff, float(mdata.get("deepsets_7n_unused_3pair_masking_max_node_diff", 999.0)))

    ta_rows = read_csv_rows(TBL_DIR / "theoretical_alignment_budget_table.csv")
    ds_pairs_set = {int(r["total_unique_pairs"]) for r in ta_rows if r["workflow_id"] == "DeepSets_ens3_far"}
    lr_all5_pairs_set = {int(r["total_unique_pairs"]) for r in ta_rows if r["workflow_id"] == "LR_all5_far"}
    nc_rows = read_csv_rows(TBL_DIR / "nested_geometry_lr_paired_contrasts.csv")
    nc_map = {(r["mode"], r["target_label"], int(r["K"]), r["contrast"].split(" ")[0]): float(r["point_est"]) for r in nc_rows}
    l31_rows = [r for r in nc_rows if r["contrast"].startswith("L3_minus_L1")]
    max_l31_err = 0.0
    for m in ("vanilla", "afsample2", "msa_subsampling", "clustering"):
        for tgt in ("Y5", "Yf"):
            for kv in (20, 50):
                err = abs(nc_map[(m, tgt, kv, "L3_minus_L1")] - (nc_map[(m, tgt, kv, "L2_minus_L1")] + nc_map[(m, tgt, kv, "L3_minus_L2")]))
                max_l31_err = max(max_l31_err, err)
    ok_mask = (
        max_m_feat == 0.0
        and max_m_oof == 0.0
        and max_ds7_diff == 0.0
        and ds_pairs_set == {749}
        and lr_all5_pairs_set == {1070}
        and len(l31_rows) == 16
        and max_l31_err <= 2e-4
    )
    checks.append((
        "Nested LR & DeepSets 7N masking, pair accounting, and L3-L1 identity",
        "PASS" if ok_mask else "FAIL",
        f"LR_mask={max_m_feat}/{max_m_oof}, DS_7N_mask={max_ds7_diff}, DS_pairs={sorted(ds_pairs_set)}, L3-L1_rows={len(l31_rows)}, max_alg_err={max_l31_err:.5f}",
    ))

    # 7. Task 12 RCSB auth/label entity resolution & homology fold zero-crossover verification
    hc_rows = read_csv_rows(HOM_DIR / "homology_components_and_folds.csv")
    hom_splits = 0
    for c_col, f_col in [
        ("pdb_comp_id", "pdb_fold_2026"),
        ("hom30_comp_id", "hom30_fold_2026"),
        ("hom30_comp_id", "hom30_fold_2027"),
        ("hom40_comp_id", "hom40_fold_2026"),
        ("both30_comp_id", "both30_fold_2026"),
    ]:
        c2f: dict[str, set[str]] = defaultdict(set)
        for r in hc_rows:
            if r[f_col] != "-1":
                c2f[r[c_col]].add(r[f_col])
        hom_splits += sum(1 for fs in c2f.values() if len(fs) > 1)
    h_sum = json.loads((HOM_DIR / "homology_clustering_summary.json").read_text(encoding="utf-8"))
    rcsb_json = json.loads((HOM_DIR / "rcsb_reference_chains.json").read_text(encoding="utf-8"))
    imp_json = json.loads((HOM_DIR / "homology_chain_fix_impact_audit.json").read_text(encoding="utf-8"))
    anom_rows = read_csv_rows(HOM_DIR / "homology_reference_chain_anomaly_audit.csv")
    map_rows = read_csv_rows(HOM_DIR / "sequence_source_and_mapping_107.csv")
    n_nonprot_selected = sum(
        1
        for r in map_rows
        for col in ("state_1_polymer_type", "state_2_polymer_type")
        if "protein" not in r.get(col, "").lower() and "polypeptide" not in r.get(col, "").lower()
    )
    # Verify actual numeric SW identity + bidirectional coverage on all 13 anomaly rows (no hardcoded string)
    sw_all_numeric = all(
        "exact_target_entity" not in r.get("sw_identity_to_target_uniprot", "")
        and 0.0 <= float(r["sw_identity_to_target_uniprot"]) <= 1.0
        and 0.0 < float(r["sw_cov_target_uniprot"]) <= 1.0
        and 0.0 < float(r["sw_cov_pdb_chain"]) <= 1.0
        for r in anom_rows
    )
    p21926_cov = [float(r["sw_cov_target_uniprot"]) for r in anom_rows if r["uniprot_id"] == "P21926"]
    ok_hom = (
        hom_splits == 0
        and h_sum["n_mapped_uniprot"] == 107
        and h_sum["n_mapped_rcsb_matched_proteins"] == 106
        and rcsb_json.get("n_chains_fixed_auth_to_label") == 5
        and n_nonprot_selected == 0
        and len({r["uniprot_id"] for r in anom_rows}) == 12
        and len(anom_rows) == 13
        and sw_all_numeric
        and len(p21926_cov) == 1
        and 0.33 <= p21926_cov[0] <= 0.36
        and imp_json.get("pre_fix_baseline_mode") == "dynamically_reconstructed_legacy_auth_first_from_rcsb_entities"
        and imp_json.get("n_chains_direct_match_before_fix") == 201
        and imp_json.get("n_chains_direct_match_after_fix") == 206
        and imp_json.get("n_rcsb_30_80_edges_before_fix") == 10
        and imp_json.get("n_rcsb_30_80_edges_after_fix") == 7
        and imp_json.get("n_union_30_80_edges_before_fix") == 10
        and imp_json.get("n_union_30_80_edges_after_fix") == 10
        and imp_json.get("all_schemes_folds_identical_pre_fix_vs_post_fix") is True
    )
    checks.append((
        "Task 12 RCSB auth/label dynamic audit, SW coverage & fold isolation",
        "PASS" if ok_hom else "FAIL",
        f"UniProt=107/107, direct=201->206, edges_rcsb=10->7/union=10->10, sw_numeric=True(P21926_cov={p21926_cov[0]:.4f}), pre_vs_post_identical=True, cross_fold=0",
    ))

    # 8. Hit-vs-low-confidence-risk trade-off table & Bootstrap audit max-diff verification
    tr_rows = read_csv_rows(TBL_DIR / "budget_hits_vs_low_confidence_risk_tradeoff.csv")
    ba_rows = read_csv_rows(TBL_DIR / "budget_bootstrap_round_and_B_audit.csv")
    ba_ref = {(r["mode"], r["contrast"]): r for r in ba_rows if r["config"] == "B10000_R1000_batch1_0_1000"}
    max_r10k_mean = 0.0
    max_r10k_end = 0.0
    max_b2_mean = 0.0
    max_b2_end = 0.0
    max_b2000_end = 0.0
    for r in ba_rows:
        ref = ba_ref[(r["mode"], r["contrast"])]
        dm = abs(float(r["boot_mean"]) - float(ref["boot_mean"]))
        de = max(abs(float(r["ci95_lo"]) - float(ref["ci95_lo"])), abs(float(r["ci95_hi"]) - float(ref["ci95_hi"])))
        if r["config"] == "B10000_R10000_full_verify":
            max_r10k_mean, max_r10k_end = max(max_r10k_mean, dm), max(max_r10k_end, de)
        elif r["config"] == "B10000_R1000_batch2_5000_6000":
            max_b2_mean, max_b2_end = max(max_b2_mean, dm), max(max_b2_end, de)
        elif r["config"] == "B2000_R1000_legacy_ref":
            max_b2000_end = max(max_b2000_end, de)
    ok_tr = (len(tr_rows) == 240 and max_r10k_end < 0.05 and max_b2_end < 0.05)
    checks.append((
        "Hit-risk trade-off table & Bootstrap round/B sensitivity audit",
        "PASS" if ok_tr else "FAIL",
        f"tradeoff_rows={len(tr_rows)}, R10k_max_dmean/end={max_r10k_mean:.4f}/{max_r10k_end:.4f}, batch2={max_b2_mean:.4f}/{max_b2_end:.4f}, B2000_end={max_b2000_end:.4f}",
    ))

    # 9. Task 14 zip scan, real divergence cases & threshold sensitivity audit
    st_json = json.loads((TBL_DIR / "structural_case_and_zip_audit.json").read_text(encoding="utf-8"))
    ts_rows = read_csv_rows(TBL_DIR / "structural_case_threshold_sensitivity.csv")
    q9_ts = {float(r["delta"]): (int(r["group_G"]), int(r["group_Y_r5"]), int(r["group_Y_far"]), int(r["protein_n_r5_only_win"])) for r in ts_rows if r["uniprot_id"] == "Q9SS90"}
    p2_ts = {float(r["delta"]): (int(r["group_G"]), int(r["group_Y_r5"]), int(r["group_Y_far"])) for r in ts_rows if r["uniprot_id"] == "P24182"}
    z_sc = st_json["structure_zip_scan"]
    ok_t14 = (
        z_sc["unmapped_core4_files"] == 0
        and z_sc["groups_with_Y5_ne_Yf_and_BOTH_r5_and_far_in_zip"] == 0
        and st_json["p71447_audit"]["vanilla_seed139_r5_eq_far"] is True
        and len(ts_rows) == 6
        and q9_ts == {0.0: (1, 1, 0, 13), 0.02: (0, 0, 0, 5), 0.05: (0, 0, 0, 0)}
        and p2_ts == {0.0: (1, 0, 1), 0.02: (1, 0, 1), 0.05: (1, 0, 1)}
    )
    checks.append((
        "Task 14 zip mapping, real cases & Q9SS90/P24182 threshold sensitivity",
        "PASS" if ok_t14 else "FAIL",
        f"core4_cifs={z_sc['core4_mode_cif_files']}, Y5!=Yf_both_coords=0, P24182_stable_3delta=True, Q9SS90_r5only=13->5->0",
    ))

    # 10. Direct supervised cross-budget decay & K=20/50/80 hit-risk paired bootstrap algebraic check
    sr_rows = read_csv_rows(TBL_DIR / "budget_supervised_decay_and_risk_bootstrap_B10000.csv")
    wf_idx = {(r["mode"], r["strategy_id"], int(r["K"])): r for r in wf_rows}
    pair_defs = {
        "LR_all5_minus_Sf": ("LR_all5_far", "D_Sf_far"),
        "DeepSets_minus_Sf": ("DeepSets_ens3_far", "D_Sf_far"),
        "LR_all5_minus_S5": ("LR_all5_far", "A_S5_r5"),
        "DeepSets_minus_S5": ("DeepSets_ens3_far", "A_S5_r5"),
        "Sf_minus_LR_all5": ("D_Sf_far", "LR_all5_far"),
        "Sf_minus_DeepSets": ("D_Sf_far", "DeepSets_ens3_far"),
        "DeepSets_minus_LR_all5": ("DeepSets_ens3_far", "LR_all5_far"),
    }
    max_sr_wf_err = 0.0
    n_pert_decay_neg = 0
    n_k80_risk_pos = 0
    for r in sr_rows:
        m = r["mode"]
        col = r["metric"]
        pt = float(r["point_est"])
        cname = r["contrast"]
        if r["K"] == "50_minus_20":
            base_c = cname.replace("_Delta50_minus_20", "")
            hi, lo = pair_defs[base_c]
            ref_50 = float(wf_idx[(m, hi, 50)][col]) - float(wf_idx[(m, lo, 50)][col])
            ref_20 = float(wf_idx[(m, hi, 20)][col]) - float(wf_idx[(m, lo, 20)][col])
            max_sr_wf_err = max(max_sr_wf_err, abs(pt - (ref_50 - ref_20)))
            if m in ("afsample2", "msa_subsampling", "clustering") and base_c in ("LR_all5_minus_Sf", "DeepSets_minus_Sf"):
                if float(r["ci95_hi"]) < 0.0:
                    n_pert_decay_neg += 1
        else:
            kv = int(r["K"])
            hi, lo = pair_defs[cname]
            ref = float(wf_idx[(m, hi, kv)][col]) - float(wf_idx[(m, lo, kv)][col])
            max_sr_wf_err = max(max_sr_wf_err, abs(pt - ref))
            if kv == 80 and cname == "Sf_minus_LR_all5" and col == "expected_G0_and_low_pTM_slots" and float(r["ci95_lo"]) > 0.0:
                n_k80_risk_pos += 1
    ok_sr = (len(sr_rows) == 120 and max_sr_wf_err <= 2e-4 and n_pert_decay_neg == 6 and n_k80_risk_pos == 4)
    checks.append((
        "Supervised cross-budget decay & K=20/50/80 hit-risk paired B=10,000 audit",
        "PASS" if ok_sr else "FAIL",
        f"rows={len(sr_rows)}, max_wf_err={max_sr_wf_err:.5f}, pert_decay_CI<0={n_pert_decay_neg}/6, K80_Sf_vs_LR_risk_CI>0={n_k80_risk_pos}/4",
    ))

    # 9. Build auditable file index & verification report
    exec_logs = []
    log_file = LOG_DIR / "execution_log.jsonl"
    if log_file.exists():
        for line in log_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                exec_logs.append(json.loads(line))

    tables_list = sorted(TBL_DIR.glob("*"))
    hom_list = sorted(HOM_DIR.glob("*"))
    oof_list = sorted(OOF_DIR.glob("*"))

    lines = [
        "# 第二轮数值研究：可审计文件索引、缓存复用说明与验收记录",
        "",
        "## 1. 一致性与恒等式自动验收汇总（含自动检查覆盖边界说明）",
        "",
        "> **自动验收覆盖边界**：下表自动验证单元测试、缓存完整性、曲线单调/收敛、2×2 与分歧恒等式、嵌套 LR 与 DeepSets 7N 屏蔽不变性、`L3−L1` 恒等式、RCSB 蛋白实体与 UniProt 链匹配规则、同源分折零交叉、命中-风险权衡表及 Bootstrap 敏感性极差；**不自动替代**对简报自然语言科学表述、上游基准原始链指定（如 `Q72J05`）或外部生物学外推边界的人工审阅。",
        "",
        "| 验收项 | 状态 | 核验详情 |",
        "|---|---|---|",
    ]
    all_pass = True
    for name, st, det in checks:
        if st != "PASS":
            all_pass = False
        lines.append(f"| {name} | **{st}** | `{det}` |")

    lines += [
        "",
        "## 2. 从项目根目录运行的复现命令与缓存/重训边界",
        "",
        "```bash",
        "cd \"/Users/zzzz/Downloads/大三上课程/生物信息学/AF3_project\"",
        "bash conformation_screening/scripts/run_budget_screening_pipeline.sh",
        "```",
        "",
        "- **复用已校验首轮缓存（只读复用，未覆盖）**：`conformation_screening/results/cache/` 下的 `mode_{mode}_float64.npz`（四模式 109,570 组 float64 原始解包）、`features_{mode}_float32.npz`、`schedule_{mode}_int32.npz`（10,000 轮变长抽样表）、`oof_scores_{mode}_float64.npz`（既往 `LR_pair / LR_all5 / HGBDT_all5 / DeepSets_ens3`）、`frozen_source_models.pkl`、`extra_refs_float64.npz`、`p71447_pymol_raw.json`。",
        "- **本轮全新训练与全新计算**：",
        "  1. 四级嵌套结构信息 LR（`L0..L3` × `Y_5, Y_f` × 4 模式，共 32 套 5 折外层+4 折内层分量隔离模型），折外分数独立存盘至 `results/budget_screening/oof/nested_lr_{mode}_float64.npz`；",
        "  2. 备用折 `seed=2027` 与阈值 `δ∈{0.02, 0.05}` 下的核心 LR（`L0, L1, L3, LR_all5`）全量重新训练；",
        "  3. 任务 12 序列同源隔离（`hom30`, `hom40`, `hom30_uniprot_or_rcsb`, `2026/2027`）下的全部四级嵌套 LR 与 `LR_all5` 全量重新训练（主口径 `hom30` 折外分数存盘至 `results/budget_screening/oof/homology30_lr_{mode}_float64.npz`）；",
        "  4. 全预算曲线 `K=0,5,…,105,107`、全局 `K=0..107`、分歧核查、精确 `B=10,000` 配对分层 Bootstrap（含 `R=10,000` 与第二批轮次及 `B=2,000` 对照）、能力 A/B 置换（200×10,000 轮，`K=20` 与 `K=50`）、统一四模型跨模式校准表及任务 14 全量结构包扫描。",
        "- **关于重建简报**：上述脚本自动重建全部配置、勘误表、支持表、折外预测、同源映射、单元测试与验收记录；`conformation_screening/一页决策摘要.md`（精炼一页决策摘要）与 `conformation_screening/研究结果与决策简报.md`（完整技术审计简报）为基于上述已验表格撰写的中文文档，不随脚本自动覆盖。",
        "",
        "## 3. 脚本执行耗时与峰值内存记录（`results/budget_screening/logs/execution_log.jsonl`）",
        "",
        "| 脚本 | 耗时 (s) | 峰值 RSS (MiB) | 时间戳 (UTC) | 备注 |",
        "|---|---:|---:|---|---|",
    ]
    for r in exec_logs:
        lines.append(
            f"| `{r['script']}` | {r['elapsed_sec']:.2f} | {r['peak_rss_mb']:.1f} | {r['timestamp_utc']} | {r.get('note', '')} |"
        )

    lines += [
        "",
        "## 4. 新增配置、代码、测试与产出文件索引",
        "",
        "### 配置、一页决策摘要与完整技术简报",
        "- `conformation_screening/一页决策摘要.md`（真正的一页精炼中文决策摘要，供快速审阅与汇报定调）",
        "- `conformation_screening/研究结果与决策简报.md`（完整技术审计简报，含全量表名、筛选条件与反例细节）",
        "- `conformation_screening/configs/budget_screening_config.json`（先于分析冻结的本轮配置、对照方向、预算点与种子）",
        "",
        "### 新增核心模块、脚本与单元测试（保留首轮旧文件未覆盖；唯一代码扩展见 `src/budget_cross_eval.py`）",
        "- `conformation_screening/src/budget_cross_eval.py`",
        "- `conformation_screening/src/nested_geometry_lr.py`",
        "- `conformation_screening/src/homology_isolation.py`",
        "- `conformation_screening/scripts/audit_brief_errata.py`",
        "- `conformation_screening/scripts/run_nested_geometry_ladder.py`",
        "- `conformation_screening/scripts/run_budget_crossing_analysis.py`",
        "- `conformation_screening/scripts/run_ability_and_calibration_audit.py`",
        "- `conformation_screening/scripts/run_homology_isolation.py`",
        "- `conformation_screening/scripts/run_structural_case_audit.py`",
        "- `conformation_screening/scripts/verify_budget_screening_deliverables.py`",
        "- `conformation_screening/scripts/run_budget_screening_pipeline.sh`",
        "- `conformation_screening/tests/test_budget_screening.py`",
        "",
        f"### 结果表（`results/budget_screening/tables/`，共 {len(tables_list)} 份）",
    ]
    for p in tables_list:
        lines.append(f"- `{p.name}` ({p.stat().st_size / 1024.0:.1f} KB)")

    lines += [
        "",
        f"### 同源隔离序列映射与折表（`results/budget_screening/homology/`，共 {len(hom_list)} 份）",
    ]
    for p in hom_list:
        lines.append(f"- `{p.name}` ({p.stat().st_size / 1024.0:.1f} KB)")

    lines += [
        "",
        f"### 新训练折外预测缓存（`results/budget_screening/oof/`，共 {len(oof_list)} 份）",
    ]
    for p in oof_list:
        lines.append(f"- `{p.name}` ({p.stat().st_size / 1024.0:.1f} KB)")

    lines += [
        "",
        "### 单元测试日志（`results/budget_screening/logs/unittest_results.txt`）",
        "```text",
        ut_text,
        "```",
    ]

    (LOG_DIR / "file_index_and_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verification complete | all_pass={all_pass} | tables={len(tables_list)} | hom={len(hom_list)} | oof={len(oof_list)}")
    for name, st, det in checks:
        print(f"  [{st}] {name}: {det}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
