#!/usr/bin/env python3
"""Tasks 01 & 02: Freeze input manifest, protocol config, legacy script path audit,
and initial errata comparison table (preserving all prior project artifacts read-only).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

CS_ROOT = Path(__file__).resolve().parents[1]
if str(CS_ROOT) not in sys.path:
    sys.path.insert(0, str(CS_ROOT))

from src.runtime import (
    DOWNLOADS_DIR,
    PROJECT_ROOT,
    append_run_log,
    collect_environment_info,
    configure_runtime_limits,
    current_peak_rss_mb,
)


EXPECTED_INPUTS = [
    {
        "input_key": "protein_data_pkl",
        "filename": "protein_data.pkl",
        "path": str(DOWNLOADS_DIR / "protein_data.pkl"),
        "expected_md5": "93f275f36da5e2b3ac0b39b9f9a8b0de",
        "source": "Zenodo 20624715 (v2)",
        "license": "CC BY-NC-SA 4.0",
        "role": "Primary 107 dual-state protein scores across AF3 modes (vanilla, afsample2, msa_subsampling, clustering) + MolProbity + pairwise TM + extra refs",
    },
    {
        "input_key": "tm_score_analysis_py",
        "filename": "TM_score_analysis.py",
        "path": str(DOWNLOADS_DIR / "TM_score_analysis.py"),
        "expected_md5": "ed4399918e54a7020f51fc803fe401e1",
        "source": "Zenodo 20624715 (v2)",
        "license": "CC BY-NC-SA 4.0",
        "role": "Original ProteinData/StateStats class definitions and key-cleaning reference",
    },
    {
        "input_key": "selected_structure_predictions_zip",
        "filename": "selected_structure_predictions (1).zip",
        "path": str(DOWNLOADS_DIR / "selected_structure_predictions (1).zip"),
        "expected_md5": "ba21b7791415d990bad23f00b2df0e0e",
        "source": "Zenodo 20624715 (v2)",
        "license": "CC BY-NC-SA 4.0",
        "role": "Selected top-1% predicted CIF/PDB coordinates for 3 proteins (P71447, P98194, Q9NR30)",
    },
    {
        "input_key": "model_quality_data_zip",
        "filename": "model_quality_data.zip",
        "path": str(DOWNLOADS_DIR / "model_quality_data.zip"),
        "expected_md5": "e2ada1f3927ff5c7c2551efe64baa729",
        "source": "Zenodo 22669617 (AFsample3)",
        "license": "Zenodo public benchmark record (Kalakoti et al., Commun. Biol. 2026)",
        "role": "External per-model confidence & TM-to-reference scores for ID-deduplicated ranking corroboration (334 target records)",
    },
]


def compute_hashes(path: Path) -> tuple[str, str, int]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest(), path.stat().st_size


def audit_legacy_scripts() -> list[dict]:
    """Inspect existing AF3_project/scripts/*.py for hardcoded output root directories."""
    rows = []
    legacy_dir = PROJECT_ROOT / "scripts"
    for py in sorted(legacy_dir.glob("*.py")):
        txt = py.read_text(encoding="utf-8")
        writes_project_results = ("PROJECT_ROOT / \"results\"" in txt) or ("PROJECT_ROOT / \"configs\"" in txt)
        rows.append(
            {
                "legacy_script": str(py.relative_to(PROJECT_ROOT)),
                "writes_to_legacy_root": writes_project_results,
                "action": "DO NOT RE-RUN; preserved read-only. All new code writes strictly inside conformation_screening/.",
            }
        )
    return rows


def build_initial_errata_rows() -> list[dict]:
    """Task 02 errata tracking table covering all audited discrepancies in prior materials."""
    return [
        {
            "errata_id": "E01",
            "category": "数值口径混淆",
            "original_location": "report/report.typ L186",
            "original_claim_or_code": "称列掩码全局前10%高D组中 G=0 占 84.1%、Q<0.50 占 62.9%",
            "evidence_source": "results/tables/03_high_d_diagnostics.csv L7: global_top10pct_D_2140 实际为 frac_G0=0.7425 (74.25%), Q_frac_below_0p50=0.5631 (56.31%)",
            "correction_reason": "报告正文数字与原表不符，且需严格区分全局前10%与逐蛋白前10%（两者非同一口径）",
            "recomputed_result": "PENDING_TASK09",
        },
        {
            "errata_id": "E02",
            "category": "过度断言（阈值排序）",
            "original_location": "report/report.typ L308; TODO.md L95",
            "original_claim_or_code": "称 δ ∈ {0, 0.02, 0.05} 下各方法相对次序没有变化 / 排序一致",
            "evidence_source": "results/tables/05_threshold_sensitivity.csv L5: afsample2 δ=0.02 时 HGBDT_all5=10.3949 > LR_all5=10.3025",
            "correction_reason": "列掩码 δ=0.02 时 HGBDT 超过 LR，排序并非始终不变；删除“排序始终不变”等绝对断言",
            "recomputed_result": "PENDING_TASK15",
        },
        {
            "errata_id": "E03",
            "category": "过度断言（换折稳定性）",
            "original_location": "report/report.typ L308; TODO.md L95",
            "original_claim_or_code": "称换折 seed=2027 重训后 LR(all5) 仍高于 LR(pair) 且一致稳健，未披露分折胜负与 HGBDT 反超",
            "evidence_source": "results/tables/05_alt_fold_retrain_stability.csv L5,L10-L11: LR_all5 vs LR_pair 为 3W-2L (vanilla) 与 4W-1L (afsample2)，且 afsample2 下 HGBDT_all5=10.4503 > LR_all5=10.3829",
            "correction_reason": "需如实报告折胜负比与次序变化，并在分量隔离的新换折上重训核验",
            "recomputed_result": "PENDING_TASK15",
        },
        {
            "errata_id": "E04",
            "category": "区间含零过度解读",
            "original_location": "report/report.typ L73, L199, L340",
            "original_claim_or_code": "称其余三候选在双模式下贡献“稳定正向增量”",
            "evidence_source": "results/tables/05_bootstrap_vs_round_uncertainty.csv L10, L23: Delta_rest3_LR 95% CI 分别为 [-0.009, +0.893] 与 [-0.002, +0.390]，均含零",
            "correction_reason": "95% 区间跨越 0，不能宣称统计显著稳定正增量；新流程按分量大小分层配对重采样复算",
            "recomputed_result": "PENDING_TASK15",
        },
        {
            "errata_id": "E05",
            "category": "评价指标命名错误",
            "original_location": "src/models_tabular.py L265; report/report.typ L199-L299",
            "original_claim_or_code": "指标标注为 pr_auc / PR-AUC",
            "evidence_source": "src/models_tabular.py L265 实际调用 sklearn.metrics.average_precision_score(y, p)",
            "correction_reason": "average_precision_score 计算的是平均精确率 AP（阶梯加权和），非梯形插值 PR-AUC；全篇统一更名为 AP",
            "recomputed_result": "全流程代码与表格统一命名为 AP (average_precision_score)",
        },
        {
            "errata_id": "E06",
            "category": "数据许可错误",
            "original_location": "README.md L44; report/report.typ L117; report/refs.bib L15; TODO.md L57",
            "original_claim_or_code": "标注 Zenodo 20624715 许可为 CC-BY 4.0",
            "evidence_source": "Zenodo record 20624715 官方许可与清单第 01 项核定为 CC BY-NC-SA 4.0",
            "correction_reason": "必须准确遵循非商业性使用-相同方式共享许可条款",
            "recomputed_result": "已更正为 CC BY-NC-SA 4.0（configs/input_manifest.json）",
        },
        {
            "errata_id": "E07",
            "category": "文献作者与期刊信息错误",
            "original_location": "report/refs.bib L12-L18",
            "original_claim_or_code": "author={Lidbrink, Carl ...}, journal={PubMed Central (PMC13588791)}",
            "evidence_source": "期刊原文与更正 (DOI 10.1038/s42004-026-02198-x & 10.1038/s42004-026-02247-5): Samuel Eriksson Lidbrink, Ivan Nissen, Jonathan Kenichi Ahrlind, Rebecca J. Howard, Erik Lindahl, Communications Chemistry 9, 300 (2026) / Correction 9, 320 (2026)",
            "correction_reason": "作者姓名、顺序、期刊名均存在实质错误，已按期刊更正核实",
            "recomputed_result": "已按 Communications Chemistry 9, 300 (2026) 及更正 9, 320 (2026) 登记正确书目",
        },
        {
            "errata_id": "E08",
            "category": "文件校验值与去重计数错误",
            "original_location": "README.md L48; TODO.md L33; results/tables/00_data_audit_summary.json L11",
            "original_claim_or_code": "README 写结构包 MD5 为 21d31138...，TODO 写 a9f...；审计表仅列 864 文件未去重",
            "evidence_source": "实测 MD5=ba21b7791415d990bad23f00b2df0e0e；864 文件含 744 CIF + 120 PDB，按 SHA-256 去重后为 808 份唯一文件，仅覆盖 3 个蛋白",
            "correction_reason": "修正校验值并明确目录/文件数不等于独立样本量",
            "recomputed_result": "PENDING_TASK03",
        },
        {
            "errata_id": "E09",
            "category": "生物学实体与残基命名错误",
            "original_location": "report/report.typ L321",
            "original_claim_or_code": "将 P98194 称为“肌浆网钙泵”；将 P71447 第 54 位写作 Asp54",
            "evidence_source": "UniProt P98194 为 ATP2C1 编码的高尔基体分泌途径 Ca2+/Mn2+-ATP 酶 SPCA1（非肌浆网 SERCA）；2WFA/2WF5/CIF 中 P71447 第 54 位为 Gln54（而非 Asp54）",
            "correction_reason": "修正蛋白生物学功能注释与催化裂口残基名称",
            "recomputed_result": "PENDING_TASK14",
        },
        {
            "errata_id": "E10",
            "category": "键解析、共享参考分量、负距离与神经网络早停泄漏",
            "original_location": "src/data_schema.py L91,L169; scripts/02_build_cache_and_folds.py L166; src/models_set.py L273,L345; src/evaluation.py L19-28",
            "original_claim_or_code": "①未封顶 D_raw=1-sym 导致负距离；②仅按 protein_idx 划分未隔离 4 个共享 PDB 双蛋白分量；③parse_canonical_key 会合并聚类模式下不同目录 seed-1；④models_set 用 seed%n_splits 耦合早停折且 train_prob 包含验证行，DeepSets/SetTransformer 忽略 edge_E；⑤uint8 抽样器仅支持固定 200 组整除 10,000",
            "evidence_source": "代码逐行审查与原始 pickle 核查（7 个共享 PDB 形成 4 个双蛋白分量；原始两两 TM 存在 >1.0 项致 M<0）",
            "correction_reason": "新管道全部重构：全四模式规范键零碰撞解包、103 连通分量贯穿内外层、D=max(0,D_raw) 封顶主口径+对比、独立破并列优先序、独立固定验证折+重拟合、int32 变长平衡抽样器",
            "recomputed_result": "PENDING_TASK03_04_10_15",
        },
        {
            "errata_id": "E11",
            "category": "外部数据解析与去重遗漏",
            "original_location": "scripts/00_audit_external.py L156-160; scripts/05_robustness_and_cases.py L662-667, L701-703",
            "original_claim_or_code": "①仅检查 Cfold 前 10 行 [0-4] 漏检 sample-5；②解析失败按行号 idx//5 凑组；③旧评估去重仅用指定参考 PDB 未含 12 个额外参考；④未处理 Cfold 5AOE 与 fold-switches 5ly6_B 共享同一 PDB 对",
            "evidence_source": "全量检查发现 Cfold 两种方法各有 132 目标（去重后 125 目标）26,400 组（去重后 25,000 组）样本号为 {0,1,2,4,5}",
            "correction_reason": "新流程全量正则提取 seed/sample、禁止行号兜底、纳入全部 219 个主库参考 PDB 并报告 5AOE/5ly6_B 剔除敏感性及共享分量重采样",
            "recomputed_result": "PENDING_TASK06",
        },
    ]


def main() -> None:
    t0 = time.time()
    rt = configure_runtime_limits(blas_threads=1, max_workers=4)
    env = collect_environment_info()

    cfg_dir = CS_ROOT / "configs"
    tbl_dir = CS_ROOT / "results" / "tables"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify all 4 read-only raw inputs
    manifest_rows = []
    for item in EXPECTED_INPUTS:
        p = Path(item["path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing required read-only input: {p}")
        md5_hex, sha_hex, n_bytes = compute_hashes(p)
        if md5_hex != item["expected_md5"]:
            raise AssertionError(
                f"MD5 mismatch for {item['filename']}: expected {item['expected_md5']}, got {md5_hex}"
            )
        manifest_rows.append(
            {
                **item,
                "actual_md5": md5_hex,
                "sha256": sha_hex,
                "size_bytes": n_bytes,
                "size_mb_decimal": round(n_bytes / 1e6, 3),
                "size_mib_binary": round(n_bytes / (1024 * 1024), 3),
                "md5_verified": True,
            }
        )

    legacy_audit = audit_legacy_scripts()

    # 2. Freeze protocol_config.json
    protocol_cfg = {
        "study_title_zh": "从置信度排序到构象覆盖——AlphaFold3 多候选结构筛选的失效机制与评价边界",
        "talk_title_zh": "AlphaFold3 给出了五个结构，为什么最后一名可能比第二名更值得看？",
        "study_nature": "已审阅探索结果后的探索性复核研究（Exploratory Verification; non-preregistered）",
        "output_root": str(CS_ROOT),
        "legacy_root_preserved_readonly": str(PROJECT_ROOT),
        "modes_all": ["vanilla", "afsample2", "msa_subsampling", "clustering"],
        "runtime_limits": rt,
        "environment": env,
        "protocol": {
            "n_proteins": 107,
            "n_components_expected": 103,
            "n_doubleton_components_expected": 4,
            "n_candidates_per_group": 5,
            "tm_min_threshold": 0.8,
            "primary_delta": 0.0,
            "sensitivity_deltas": [0.0, 0.02, 0.05],
            "distance_definition": "D_ij = max(0.0, 1.0 - 0.5*(TM_ij + TM_ji)), diagonal=0.0; D_raw also archived",
            "tie_break_primary_seed": 20261213,
            "tie_break_sensitivity_seeds": [20261213, 20261214, 20261215, 20261216, 20261217],
            "budget_tie_primary_seed": 13344,
            "budget_tie_sensitivity_seeds": [13344, 13345, 13346, 13347, 13348],
            "simulation_seed": 12345,
            "n_simulation_rounds": 10000,
            "simulation_chunk_rounds": 500,
            "cv_outer_folds": 5,
            "cv_outer_seed": 2026,
            "cv_alt_seed": 2027,
            "cv_inner_folds": 4,
            "within_fold_k": 4,
            "within_fold_total_k": 20,
            "global_focus_ks": [5, 10, 21, 32, 107],
            "bootstrap_n_resamples": 2000,
            "bootstrap_seed": 27182,
            "perm_n_repeats": 200,
            "perm_seed": 54321,
            "deepsets_init_seeds": [101, 202, 303],
            "deepsets_val_split_seed": 7777,
            "deepsets_batch_seed": 8888,
            "deepsets_dropout_seed": 9999,
            "weighting": "Per mode, protein p with n_p groups gets weight w = 1/n_p per group (total W=107).",
            "external_afsample3_expected_targets": 334,
            "p71447_experimental_pdbs": ["2WFA", "2WF5"],
            "extra_ref_pdbs": {"Q9NR30": "6L5N", "P98194": "8IWP", "P98194_singleton": "8IWR"},
        },
        "literature_verified": {
            "primary_dataset_paper": {
                "authors": [
                    "Samuel Eriksson Lidbrink",
                    "Ivan Nissen",
                    "Jonathan Kenichi Ahrlind",
                    "Rebecca J. Howard",
                    "Erik Lindahl",
                ],
                "title": "Several multiple sequence alignment-perturbing methods enhance AlphaFold3 sampling of alternative protein states",
                "journal": "Communications Chemistry",
                "volume": 9,
                "article_number": 300,
                "year": 2026,
                "doi": "10.1038/s42004-026-02198-x",
                "pmcid": "PMC13588791",
                "author_correction_doi": "10.1038/s42004-026-02247-5",
                "author_correction_article": 320,
                "zenodo_record": "https://zenodo.org/records/20624715",
                "zenodo_license": "CC BY-NC-SA 4.0",
            },
            "external_dataset_paper": {
                "authors": ["Yogesh Kalakoti", "Alexander Korsunsky", "Björn Wallner"],
                "title": "AFsample3 generates and selects multiple conformational states with AlphaFold3",
                "journal": "Communications Biology",
                "year": 2026,
                "doi": "10.1038/s42003-026-11284-8",
                "zenodo_record": "https://zenodo.org/records/22669617",
            },
        },
        "legacy_script_audit": legacy_audit,
    }

    (cfg_dir / "protocol_config.json").write_text(
        json.dumps(protocol_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (cfg_dir / "input_manifest.json").write_text(
        json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (tbl_dir / "01_input_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with (tbl_dir / "01_legacy_script_path_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(legacy_audit[0].keys()))
        w.writeheader()
        w.writerows(legacy_audit)

    # 3. Initial errata table (Task 02)
    errata = build_initial_errata_rows()
    with (tbl_dir / "02_errata_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(errata[0].keys()))
        w.writeheader()
        w.writerows(errata)

    elapsed = time.time() - t0
    peak_mb = current_peak_rss_mb()
    append_run_log(
        "run_01_02_protocol_and_errata.py",
        f"{sys.executable} scripts/run_01_02_protocol_and_errata.py",
        elapsed,
        peak_mb,
        {"n_inputs_verified": len(manifest_rows), "n_errata_items": len(errata)},
    )
    print(f"Tasks 01-02 initialized in {elapsed:.2f}s | Peak RSS {peak_mb:.1f} MB | All 4 input MD5s verified.")


if __name__ == "__main__":
    main()
