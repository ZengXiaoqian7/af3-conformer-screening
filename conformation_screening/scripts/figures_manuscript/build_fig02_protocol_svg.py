#!/usr/bin/env python3
"""Build Figure 2 (Selection-vs-ranking formulation & within-fold component-isolated protocol)
as a pure, editable vector SVG -> vector PDF + 450 DPI PNG (via Typst).

Explicitly distinguishes:
  - Within-group selection (r_5 requires 0 alignments; far requires 4 anchor alignments)
  - Across-protein ranking (S_5 requires 1 pair D_5 per protein; S_f requires 4 pairs)
  - Primary within-fold equal-quota budget evaluation (k = K/5 per fold, summed across 5 folds)
  - Primary shared-reference component folds (103 comp., 22/21/22/21/21) vs. 30% homology-isolated
    folds (99/98 comp., 22/22/21/21/21), avoiding overbroad 'leak-free' claims.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from PIL import Image

CS_ROOT = Path(__file__).resolve().parents[2]
TBL_DIR = CS_ROOT / "results" / "budget_screening" / "tables"
HOM_DIR = CS_ROOT / "results" / "budget_screening" / "homology"
FIG_DIR = CS_ROOT / "results" / "budget_screening" / "figures_manuscript"
TYPST_BIN = (
    os.environ.get("TYPST_BIN")
    or shutil.which("typst")
    or "/opt/homebrew/bin/typst"
)

PAL = {
    "sf": "#E64B35",
    "s5": "#8491B4",
    "navy": "#3C5488",
    "teal": "#00A087",
    "cyan": "#4DBBD5",
    "ink": "#1F2328",
    "muted": "#555B65",
    "border": "#D4DBE3",
    "surface": "#F7F9FB",
}


def load_stats() -> dict:
    with (TBL_DIR / "protocol_cache_integrity_audit.csv").open("r", encoding="utf-8") as f:
        ic = list(csv.DictReader(f))
    hom = json.loads((HOM_DIR / "homology_clustering_summary.json").read_text(encoding="utf-8"))
    with (TBL_DIR / "theoretical_alignment_budget_table.csv").open("r", encoding="utf-8") as f:
        ta = list(csv.DictReader(f))
    pairs = {
        r["workflow_id"]: int(r["total_unique_pairs"])
        for r in ta
        if r["mode"] == "vanilla" and int(r["K"]) == 20
    }
    return {
        "n_prots": int(ic[0]["n_proteins"]),
        "n_groups": sum(int(r["n_groups"]) for r in ic),
        "pdb_comp": hom["schemes"]["pdb_only_ref_2026"]["n_components"],
        "pdb_folds": hom["schemes"]["pdb_only_ref_2026"]["fold_sizes"],
        "h30_comp": hom["schemes"]["hom30_cov80_union_pdb_2026"]["n_components"],
        "u30_comp": hom["schemes"]["hom30_uniprot_or_rcsb_union_pdb_2026"]["n_components"],
        "h30_folds": hom["schemes"]["hom30_cov80_union_pdb_2026"]["fold_sizes"],
        "pairs": pairs,
    }


def build_svg(st: dict) -> str:
    p = st["pairs"]
    pdb_f_str = " / ".join(str(x) for x in st["pdb_folds"])
    h30_f_str = " / ".join(str(x) for x in st["h30_folds"])

    # Panel b: 5 equal-quota mini-fold columns symmetrically centered inside x = 20..476
    wf_cols = []
    bx0 = 44
    bw = 72
    bgap = 12
    by = 368
    for fi, fsz in enumerate(st["pdb_folds"]):
        x = bx0 + fi * (bw + bgap)
        wf_cols.append(
            f'<rect x="{x}" y="{by}" width="{bw}" height="82" rx="4" fill="#FFFFFF" stroke="{PAL["border"]}" stroke-width="1"/>'
        )
        wf_cols.append(
            f'<text x="{x + bw/2:.1f}" y="{by + 14}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{PAL["ink"]}">Fold {fi+1} ({fsz})</text>'
        )
        # Top k/5 highlighted bars (reviewed) + remaining muted bars (unreviewed)
        for bi in range(6):
            ry = by + 21 + bi * 9.3
            w_bar = 54 - bi * 5.2
            in_k = bi < 2
            col_b = PAL["teal"] if (in_k and (bi == 0 or fi % 2 == 0)) else (PAL["sf"] if in_k else "#DCE1E7")
            op_b = "0.90" if in_k else "0.70"
            wf_cols.append(
                f'<rect x="{x + 9}" y="{ry:.1f}" width="{w_bar:.1f}" height="6.2" rx="1.5" fill="{col_b}" opacity="{op_b}"/>'
            )
        # Equal-quota cutoff dashed line inside each fold
        wf_cols.append(
            f'<line x1="{x + 4}" y1="{by + 39.2}" x2="{x + bw - 4}" y2="{by + 39.2}" stroke="{PAL["navy"]}" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="190mm" height="106mm" viewBox="0 0 950 530">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["muted"]}"/>
    </marker>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["navy"]}"/>
    </marker>
    <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["cyan"]}"/>
    </marker>
    <style>
      text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
    </style>
  </defs>

  <rect x="0" y="0" width="950" height="530" fill="#FFFFFF"/>

  <!-- ==================== PANEL a: SELECTION vs. RANKING ==================== -->
  <text x="14" y="25" font-size="14" font-weight="700" fill="#000000">a</text>
  <text x="34" y="25" font-size="12.5" font-weight="700" fill="#111111">Decoupling within-group selection from across-protein ranking</text>

  <!-- Box 1: Within-group selection (5 -> 2) -->
  <rect x="20" y="40" width="278" height="206" rx="6" fill="{PAL["surface"]}" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="34" y="61" font-size="10.8" font-weight="700" fill="{PAL["ink"]}">1. Within-group selection (retain 2 of 5)</text>
  <line x1="34" y1="69" x2="284" y2="69" stroke="#E3E8EE" stroke-width="1"/>
  <text x="34" y="86" font-size="9.2" fill="{PAL["muted"]}">Anchor <tspan font-style="italic" font-weight="700" fill="{PAL["navy"]}">r</tspan><tspan dy="2" font-size="7" fill="{PAL["navy"]}">1</tspan><tspan dy="-2"> (highest pLDDT) is always retained.</tspan></text>

  <!-- Selection target r5 card -->
  <rect x="34" y="99" width="250" height="60" rx="4" fill="#FFFFFF" stroke="{PAL["s5"]}" stroke-width="1.3"/>
  <text x="45" y="116" font-size="10.2" font-weight="700" fill="{PAL["s5"]}">Target <tspan font-style="italic">r</tspan><tspan dy="2" font-size="7.5">5</tspan><tspan dy="-2"> (lowest-pLDDT conformer)</tspan></text>
  <text x="45" y="132" font-size="8.9" fill="{PAL["ink"]}">Select directly by pLDDT rank order alone.</text>
  <text x="45" y="148" font-size="8.8" font-weight="700" fill="{PAL["teal"]}">Selection alignment cost: 0 pairs</text>

  <!-- Selection target far card -->
  <rect x="34" y="170" width="250" height="62" rx="4" fill="#FFFFFF" stroke="{PAL["sf"]}" stroke-width="1.3"/>
  <text x="45" y="187" font-size="10.2" font-weight="700" fill="{PAL["sf"]}">Target far (most distant from <tspan font-style="italic">r</tspan><tspan dy="2" font-size="7.5">1</tspan><tspan dy="-2">)</tspan></text>
  <text x="45" y="203" font-size="8.9" fill="{PAL["ink"]}">argmax <tspan font-style="italic">D</tspan>(<tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">1</tspan><tspan dy="-2">, </tspan><tspan font-style="italic">j</tspan>) over <tspan font-style="italic">j</tspan> &#8712; &#123;<tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">2</tspan><tspan dy="-2">..</tspan><tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">5</tspan><tspan dy="-2">&#125;.</tspan></text>
  <text x="45" y="220" font-size="8.8" font-weight="700" fill="{PAL["sf"]}">Selection alignment cost: 4 pairs / group</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="301" y1="143" x2="321" y2="143" stroke="{PAL["muted"]}" stroke-width="1.4" marker-end="url(#arr)"/>

  <!-- Box 2: Across-protein ranking signals -->
  <rect x="325" y="40" width="332" height="206" rx="6" fill="#FFFFFF" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="339" y="61" font-size="10.8" font-weight="700" fill="{PAL["ink"]}">2. Across-protein ranking score (<tspan font-style="italic">N</tspan> = {st["n_prots"]})</text>
  <line x1="339" y1="69" x2="643" y2="69" stroke="#E3E8EE" stroke-width="1"/>

  <!-- Rule S5 -->
  <rect x="339" y="79" width="304" height="46" rx="4" fill="#F4F6FA" stroke="{PAL["s5"]}" stroke-width="1.1"/>
  <text x="349" y="95" font-size="10.0" font-weight="700" fill="{PAL["ink"]}">
    <tspan font-style="italic" fill="{PAL["s5"]}">S</tspan><tspan dy="2" font-size="7.2" fill="{PAL["s5"]}">5</tspan><tspan dy="-2"> = </tspan><tspan font-style="italic">D</tspan><tspan dy="2" font-size="7.2">5</tspan><tspan dy="-2"> &#215; </tspan><tspan font-style="italic">Q</tspan><tspan dy="2" font-size="7.2">5</tspan><tspan dy="-2" font-weight="400" fill="{PAL["muted"]}">  (distance </tspan><tspan font-style="italic" font-weight="400" fill="{PAL["muted"]}">r</tspan><tspan dy="2" font-size="7" fill="{PAL["muted"]}">1</tspan><tspan dy="-2" font-weight="400" fill="{PAL["muted"]}">&#8211;</tspan><tspan font-style="italic" font-weight="400" fill="{PAL["muted"]}">r</tspan><tspan dy="2" font-size="7" fill="{PAL["muted"]}">5</tspan><tspan dy="-2" font-weight="400" fill="{PAL["muted"]}"> &#215; min pTM)</tspan>
  </text>
  <text x="349" y="114" font-size="8.6" fill="{PAL["navy"]}" font-weight="600">Ranking needs 1 pair / protein ({p["S5_r5"]} total); <tspan font-style="italic">r</tspan><tspan dy="1.8" font-size="6.8">5</tspan><tspan dy="-1.8"> selection needs 0.</tspan></text>

  <!-- Rule Sf -->
  <rect x="339" y="133" width="304" height="44" rx="4" fill="#FDF3F1" stroke="{PAL["sf"]}" stroke-width="1.1"/>
  <text x="349" y="149" font-size="10.0" font-weight="700" fill="{PAL["ink"]}">
    <tspan font-style="italic" fill="{PAL["sf"]}">S</tspan><tspan dy="2" font-size="7.2" fill="{PAL["sf"]}">f</tspan><tspan dy="-2"> = </tspan><tspan font-style="italic">D</tspan><tspan dy="2" font-size="7.2">f</tspan><tspan dy="-2"> &#215; </tspan><tspan font-style="italic">Q</tspan><tspan dy="2" font-size="7.2">f</tspan><tspan dy="-2" font-weight="400" fill="{PAL["muted"]}">  (max anchor distance &#215; min pTM)</tspan>
  </text>
  <text x="349" y="167" font-size="8.6" fill="{PAL["sf"]}" font-weight="600">Ranking requires 4 anchor pairs / protein ({p["Sf_far"]} total; shared with far).</text>

  <!-- Supervised models summary -->
  <rect x="339" y="185" width="304" height="48" rx="4" fill="{PAL["surface"]}" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="349" y="201" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">Supervised verifiers (theoretical unique pairs, <tspan font-style="italic">N</tspan> = {st["n_prots"]})</text>
  <text x="349" y="218" font-size="8.6" fill="{PAL["muted"]}">
    <tspan font-weight="700" fill="{PAL["cyan"]}">LR (+D&#8325;)</tspan>: {p["LR_L1_r5"]} (1<tspan font-style="italic">N</tspan>)  &#183;  <tspan font-weight="700" fill="{PAL["teal"]}">Deep Sets</tspan>: {p["DeepSets_ens3_far"]} (7<tspan font-style="italic">N</tspan>)  &#183;  <tspan font-weight="700" fill="{PAL["navy"]}">LR (all-5)</tspan>: {p["LR_all5_far"]:,} (10<tspan font-style="italic">N</tspan>)
  </text>

  <!-- Arrow 2 -> 3 -->
  <line x1="660" y1="143" x2="680" y2="143" stroke="{PAL["muted"]}" stroke-width="1.4" marker-end="url(#arr)"/>

  <!-- Box 3: 2x2 Factorial Decoupling Matrix -->
  <rect x="684" y="40" width="248" height="206" rx="6" fill="{PAL["surface"]}" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="698" y="61" font-size="10.8" font-weight="700" fill="{PAL["ink"]}">3. Controlled 2&#215;2 decoupling</text>
  <line x1="698" y1="69" x2="918" y2="69" stroke="#E3E8EE" stroke-width="1"/>

  <!-- Column headers (Review target) -->
  <text x="832" y="84" text-anchor="middle" font-size="8.5" font-weight="700" fill="{PAL["cyan"]}">Selection effect &#8594;</text>
  <text x="794" y="99" text-anchor="middle" font-size="9.2" font-weight="700" fill="{PAL["s5"]}">Review <tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">5</tspan></text>
  <text x="874" y="99" text-anchor="middle" font-size="9.2" font-weight="700" fill="{PAL["sf"]}">Review far</text>

  <!-- Row labels (Ranking signal) -->
  <text x="748" y="131" text-anchor="end" font-size="9.2" font-weight="700" fill="{PAL["s5"]}">Rank <tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">5</tspan></text>
  <text x="748" y="182" text-anchor="end" font-size="9.2" font-weight="700" fill="{PAL["sf"]}">Rank <tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">f</tspan></text>

  <!-- Vertical Ranking arrow on left -->
  <line x1="704" y1="120" x2="704" y2="188" stroke="{PAL["s5"]}" stroke-width="1.3" marker-end="url(#arr)"/>
  <text x="699" y="155" text-anchor="middle" font-size="8.0" font-weight="700" fill="{PAL["s5"]}" transform="rotate(-90 699 155)">Ranking</text>

  <!-- Four 2x2 cells -->
  <rect x="756" y="108" width="74" height="42" rx="4" fill="#FFFFFF" stroke="{PAL["s5"]}" stroke-width="1.3"/>
  <text x="793" y="126" text-anchor="middle" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">A (<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">5</tspan><tspan dy="-2">, </tspan><tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">5</tspan><tspan dy="-2">)</tspan></text>
  <text x="793" y="141" text-anchor="middle" font-size="8.0" fill="{PAL["muted"]}">Baseline</text>

  <rect x="838" y="108" width="74" height="42" rx="4" fill="#FFFFFF" stroke="{PAL["border"]}" stroke-width="1.1"/>
  <text x="875" y="126" text-anchor="middle" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">C (<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">5</tspan><tspan dy="-2">, far)</tspan></text>
  <text x="875" y="141" text-anchor="middle" font-size="8.0" fill="{PAL["muted"]}">Hybrid</text>

  <rect x="756" y="158" width="74" height="42" rx="4" fill="#FFFFFF" stroke="{PAL["border"]}" stroke-width="1.1"/>
  <text x="793" y="176" text-anchor="middle" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">B (<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">f</tspan><tspan dy="-2">, </tspan><tspan font-style="italic">r</tspan><tspan dy="2" font-size="7">5</tspan><tspan dy="-2">)</tspan></text>
  <text x="793" y="191" text-anchor="middle" font-size="8.0" fill="{PAL["muted"]}">Hybrid</text>

  <rect x="838" y="158" width="74" height="42" rx="4" fill="#FDF3F1" stroke="{PAL["sf"]}" stroke-width="1.3"/>
  <text x="875" y="176" text-anchor="middle" font-size="9.5" font-weight="700" fill="{PAL["sf"]}">D (<tspan font-style="italic">S</tspan><tspan dy="2" font-size="7">f</tspan><tspan dy="-2">, far)</tspan></text>
  <text x="875" y="191" text-anchor="middle" font-size="8.0" fill="{PAL["sf"]}">Most distant</text>

  <text x="808" y="220" text-anchor="middle" font-size="8.4" fill="{PAL["muted"]}">Net &#916;(<tspan font-style="italic">K</tspan>) = D &#8722; A = Ranking + Selection</text>
  <text x="808" y="234" text-anchor="middle" font-size="8.2" fill="{PAL["muted"]}">Interaction <tspan font-style="italic">I</tspan> = (D &#8722; B) &#8722; (C &#8722; A)</text>

  <!-- ==================== PANEL b: PRIMARY WITHIN-FOLD BUDGET PROTOCOL ==================== -->
  <text x="14" y="276" font-size="14" font-weight="700" fill="#000000">b</text>
  <text x="34" y="276" font-size="12.5" font-weight="700" fill="#111111">Primary within-fold equal-quota budget evaluation</text>

  <rect x="20" y="288" width="456" height="226" rx="6" fill="{PAL["surface"]}" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="36" y="308" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">Each round (repeated 10,000&#215;): draw 1 group / protein, rank inside each test fold</text>
  <text x="36" y="324" font-size="8.8" fill="{PAL["muted"]}">Equal per-fold quota <tspan font-style="italic" font-weight="700" fill="{PAL["navy"]}">k</tspan> = <tspan font-style="italic" font-weight="700" fill="{PAL["navy"]}">K</tspan>/5:  <tspan font-weight="700" fill="{PAL["ink"]}">K = 20</tspan> (4/fold) &#183; <tspan font-weight="700" fill="{PAL["ink"]}">K = 50</tspan> (10/fold) &#183; <tspan font-weight="700" fill="{PAL["ink"]}">K = 80</tspan> (16/fold)</text>

  <!-- Subtle legend above fold columns -->
  <rect x="36" y="340" width="9" height="7" rx="1.5" fill="{PAL["teal"]}"/>
  <text x="49" y="346.5" font-size="8.2" fill="{PAL["ink"]}">Dual-state hit (<tspan font-style="italic">Y</tspan> = 1)</text>
  <rect x="148" y="340" width="9" height="7" rx="1.5" fill="{PAL["sf"]}"/>
  <text x="161" y="346.5" font-size="8.2" fill="{PAL["ink"]}">Low-conf. unhit (<tspan font-style="italic">G</tspan> = 0 &#8743; pTM<tspan dy="1.8" font-size="6.4">2nd</tspan><tspan dy="-1.8"> &lt; 0.5)</tspan></text>
  <line x1="354" y1="343.5" x2="372" y2="343.5" stroke="{PAL["navy"]}" stroke-width="1.3" stroke-dasharray="3,2"/>
  <text x="377" y="346.5" font-size="8.2" font-weight="700" fill="{PAL["navy"]}">Top <tspan font-style="italic">k</tspan> = <tspan font-style="italic">K</tspan>/5</text>

  <!-- Five within-fold columns -->
  {"".join(wf_cols)}

  <!-- Sum bracket + footer note -->
  <path d="M 80 454 L 80 465 L 416 465 L 416 454" fill="none" stroke="{PAL["navy"]}" stroke-width="1.2"/>
  <text x="248" y="481" text-anchor="middle" font-size="9.1" font-weight="700" fill="{PAL["navy"]}">Sum hits &amp; low-confidence slots across 5 folds &#8594; average over 10,000 rounds</text>
  <text x="248" y="499" text-anchor="middle" font-size="8.4" fill="{PAL["muted"]}">Global merged ranking across all 107 proteins is evaluated separately as sensitivity.</text>

  <!-- ==================== PANEL c: COMPONENT & HOMOLOGY ISOLATION ==================== -->
  <text x="494" y="276" font-size="14" font-weight="700" fill="#000000">c</text>
  <text x="514" y="276" font-size="12.5" font-weight="700" fill="#111111">Shared-reference and homology-isolated grouping</text>

  <rect x="498" y="288" width="434" height="226" rx="6" fill="#FFFFFF" stroke="{PAL["border"]}" stroke-width="1"/>

  <!-- Primary grouping row -->
  <rect x="514" y="304" width="402" height="60" rx="4" fill="{PAL["surface"]}" stroke="{PAL["s5"]}" stroke-width="1.2"/>
  <text x="526" y="322" font-size="9.8" font-weight="700" fill="{PAL["ink"]}">Primary: Shared-reference component isolation (103 components)</text>
  <text x="526" y="338" font-size="8.7" fill="{PAL["muted"]}">Proteins sharing any designated PDB reference structure are grouped together.</text>
  <text x="526" y="354" font-size="8.8" font-weight="700" fill="{PAL["navy"]}">5-fold sizes: {pdb_f_str} proteins  &#183;  0 cross-fold component splits</text>

  <!-- Homology-isolated sensitivity row -->
  <rect x="514" y="374" width="402" height="62" rx="4" fill="#EEF8F6" stroke="{PAL["teal"]}" stroke-width="1.2"/>
  <text x="526" y="392" font-size="9.8" font-weight="700" fill="{PAL["teal"]}">Sensitivity: 30% sequence-homology isolation ({st["h30_comp"]} / {st["u30_comp"]} components)</text>
  <text x="526" y="408" font-size="8.7" fill="{PAL["ink"]}">BLOSUM62 Smith&#8211;Waterman (&#8805;30% identity, &#8805;80% bidirectional cov.) &#8746; shared PDB.</text>
  <text x="526" y="425" font-size="8.8" font-weight="700" fill="{PAL["teal"]}">5-fold sizes: {h30_f_str} proteins  &#183;  0 cross-fold component splits</text>

  <!-- Paired inference strip -->
  <rect x="514" y="446" width="402" height="54" rx="4" fill="{PAL["surface"]}" stroke="{PAL["border"]}" stroke-width="1"/>
  <text x="526" y="464" font-size="9.5" font-weight="700" fill="{PAL["ink"]}">Paired uncertainty &amp; audit scope</text>
  <text x="526" y="479" font-size="8.5" fill="{PAL["muted"]}">Component-stratified bootstrap (<tspan font-style="italic">B</tspan> = 10,000, <tspan font-style="italic">R</tspan><tspan dy="2" font-size="6.8">boot</tspan><tspan dy="-2"> = 1,000; verified vs. 10,000 on 16 contrasts).</tspan></text>
  <text x="526" y="493" font-size="8.3" fill="{PAL["muted"]}">Proxy-sequence isolation reduces near-homolog overlap; twilight zone (24&#8211;28%) remains unmerged.</text>
</svg>
'''
    return svg


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    st = load_stats()
    svg_str = build_svg(st)

    svg_path = FIG_DIR / "fig02_protocol_and_formulation.svg"
    pdf_path = FIG_DIR / "fig02_protocol_and_formulation.pdf"
    png_path = FIG_DIR / "fig02_protocol_and_formulation.png"

    svg_path.write_text(svg_str, encoding="utf-8")

    typ_src = (
        '#set page(width: 190mm, height: 106mm, margin: 0mm, fill: white)\n'
        f'#image("/{svg_path.relative_to(CS_ROOT).as_posix()}", width: 190mm, height: 106mm)\n'
    )
    subprocess.run(
        [TYPST_BIN, "compile", "--root", str(CS_ROOT), "-", str(pdf_path)],
        input=typ_src,
        text=True,
        check=True,
    )
    subprocess.run(
        [TYPST_BIN, "compile", "--root", str(CS_ROOT), "--format", "png", "--ppi", "450", "-", str(png_path)],
        input=typ_src,
        text=True,
        check=True,
    )
    with Image.open(png_path) as im:
        im.save(png_path, dpi=(450, 450))
        print(
            f"Saved fig02_protocol_and_formulation (.svg {svg_path.stat().st_size/1024:.1f} KB, "
            f".pdf {pdf_path.stat().st_size/1024:.1f} KB, 450-DPI .png {im.size[0]}x{im.size[1]})"
        )


if __name__ == "__main__":
    main()
