# af3-conformer-screening

分析 AlphaFold 3 多候选预测里的两个问题：单次输出的 5 个结构里置信度排序为什么容易漏掉另一构象，以及跨蛋白筛选时怎么避开低质假多样性。

数据基于 107 个双态蛋白 × 4 种采样模式（[Zenodo 20624715](https://zenodo.org/records/20624715)），并在 334 个不重叠双态蛋白（[AFsample3 / Zenodo 22669617](https://zenodo.org/records/22669617)）上做了外部对照。

## 结论

- 83%–87% 的五候选组本来就没采到双态；但就算采到了，按 pLDDT 只留前两名也会丢掉 71%–80%，比固定第 1 名后随机挑一个还差（换 `pTM` / `−PAE` 更差）。外部 334 个蛋白也是这样，千模型全池截断 Top-2 会丢掉 97%–98%。
- 原因主要是置信度会系统性偏向高频出现的那一态，把另一态挤到第 5 名（`r5` 对立态占比 83.5%，平均 pLDDT 仍有 86.2，并不是画崩的噪声）。
- 跨蛋白直接比结构距离会混进一堆低 `pTM` 发散结构（Top-10% 里五到七成非双态）。零训练的 `(D + 0.01) * Q^4`（`Q = min(pTM)`）在 `K=20` 就能追平逻辑回归和 Deep Sets，`+0.01` 顺便避免了 `D = 0` 的刚性组被清零。
- 蛋白内区分双态时，原始距离 `D_far` 的 AUROC 反而高于所有监督模型；跨蛋白上的优势主要来自学到了蛋白级先验。按精确序列比对收紧同源隔离（103 → 86 分量）后结论不变。

## 目录

```text
conformation_screening/
├── scripts_v3/              # 主分析脚本、单元测试与 R 绘图脚本
├── results/refactored_v3/   # 汇总结果表、6 张主图（PDF/SVG/PNG）、图注与 SHA-256 校验清单
├── src/ & configs/          # 数据解包、同源映射、模型与环境配置
└── scripts/ & results/      # 早期实验脚本与归档结果
```

## 复现

原始预测的大文件没放进仓库，需要自己从上面两个 Zenodo 链接下载，然后在 `conformation_screening/src/runtime.py` 里改一下本地数据路径。

```bash
# 跑单元测试
python3 -m unittest conformation_screening/scripts_v3/test_v3_pipeline.py -v

# 校验结果表、脚本和图件的 SHA-256
python3 conformation_screening/scripts_v3/figures_manuscript/generate_manifest_sha256_v3.py --verify

# 重画 6 张主图（需要 Conda 环境 af3-figures）
bash conformation_screening/scripts_v3/figures_manuscript/run_figures_v3.sh
```

## 说明

- 主数据按 [Zenodo 20624715](https://zenodo.org/records/20624715) 的 `CC BY-NC-SA 4.0` 协议使用；外部数据来自 [Zenodo 22669617](https://zenodo.org/records/22669617)。
- 主基准里全是双态蛋白，没有单态刚性蛋白作负对照，真要拿去扫未知蛋白库之前得重新校准阈值。
