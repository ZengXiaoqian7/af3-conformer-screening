#!/usr/bin/env Rscript
# Figure 6: Boundary audits — case threshold sensitivity and 30% homology-isolated robustness.
# Addresses:
#   - Panel a: Unified y-axis (0-72) across P24182 & Q9SS90 so 62 vs. 13 are visually proportional;
#              representative single-seed hit status decoupled into a separate check/cross strip (no bar alpha mixing).
#   - Panel b: 30% sequence-homology isolation across all 4 modes & 3 core contrasts, transparently
#              highlighting that MSA clustering Delta(50)-Delta(20) slightly crosses zero [-0.004, +1.36].

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))

ts_tbl  <- read_csv(file.path(TBL_DIR, "structural_case_threshold_sensitivity.csv"), show_col_types = FALSE)
hom_con <- read_csv(file.path(TBL_DIR, "homology_isolation_paired_contrasts.csv"), show_col_types = FALSE)

# --- Panel a: Threshold sensitivity with UNIFIED y-axis & decoupled single-seed status strip ---
df_a <- ts_tbl %>%
  mutate(
    win_count = ifelse(case_type == "far_only_win", protein_n_far_only_win, protein_n_r5_only_win),
    case_lbl  = factor(
      ifelse(
        case_type == "far_only_win",
        'bold("P24182") * " (far-only wins)"',
        'bold("Q9SS90") * " (" * italic(r)[5] * "-only wins)"'
      ),
      levels = c(
        'bold("P24182") * " (far-only wins)"',
        'bold("Q9SS90") * " (" * italic(r)[5] * "-only wins)"'
      )
    ),
    delta_lbl = factor(ifelse(delta == 0, "0", sprintf("%.2f", delta)), levels = c("0", "0.02", "0.05")),
    grp_hit   = ifelse(case_type == "far_only_win", group_Y_far == 1, group_Y_r5 == 1),
    bar_fill  = ifelse(case_type == "far_only_win", "far", "r5"),
    seed_sym  = ifelse(grp_hit, "\u2713", "\u00d7"),
    seed_col  = ifelse(grp_hit, PAL$deepsets, PAL$crimson)
  )

p2_gap <- unique(ts_tbl$far_TM_gap[ts_tbl$uniprot_id == "P24182"])[1]
q9_gap <- unique(ts_tbl$r5_TM_gap[ts_tbl$uniprot_id == "Q9SS90"])[1]
seed_hdr <- tibble(
  case_lbl = factor(levels(df_a$case_lbl), levels = levels(df_a$case_lbl)),
  txt      = c(
    sprintf("Seed 148 (|\u0394TM| = %.3f)", p2_gap),
    sprintf("Seed 112 (|\u0394TM| = %.3f)", q9_gap)
  )
)

p_a <- ggplot(df_a, aes(x = delta_lbl, y = win_count, fill = bar_fill)) +
  # Dedicated top status strip separating representative-seed hit status from protein-level counts
  annotate("rect", xmin = 0.5, xmax = 3.5, ymin = 71, ymax = 88, fill = "#F6F8FA", colour = "#DCE2EA", linewidth = 0.35) +
  geom_col(width = 0.54, colour = NA, alpha = 0.90) +
  geom_text(
    aes(label = win_count),
    vjust = -0.35, size = 2.25, family = "Helvetica", fontface = "bold", colour = "#1F2328"
  ) +
  # Separate representative-seed status markers inside top band
  geom_text(
    data = seed_hdr,
    aes(x = 2.0, y = 83.2, label = txt),
    inherit.aes = FALSE,
    family = "Helvetica", fontface = "bold", size = 1.9, colour = "#333840"
  ) +
  geom_text(
    aes(x = delta_lbl, y = 75.2, label = seed_sym, colour = I(seed_col)),
    family = "Helvetica", fontface = "bold", size = 2.7
  ) +
  facet_wrap(~ case_lbl, nrow = 1, scales = "fixed", labeller = label_parsed) +
  scale_fill_manual(values = c(far = PAL$sf, r5 = PAL$s5), guide = "none") +
  scale_y_continuous(breaks = seq(0, 60, by = 20), limits = c(0, 91), expand = c(0.01, 0)) +
  labs(
    title    = "Case threshold sensitivity",
    subtitle = "Bars: unique-win groups (of 200/protein); box: seed hit",
    x        = expression("State-assignment margin, " * delta),
    y        = "Unique-win groups (of 200)"
  ) +
  theme_nature() +
  theme(
    panel.spacing = unit(9, "pt"),
    strip.text    = element_text(size = 7.0, face = "bold", colour = "#111111"),
    plot.margin   = margin(5, 10, 4, 5)
  )

# --- Panel b: Homology-isolated robustness across 3 grouping protocols ---
sch_order <- c("pdb_only_ref_2026", "hom30_cov80_union_pdb_2026", "hom30_uniprot_or_rcsb_union_pdb_2026")
sch_labels <- c(
  pdb_only_ref_2026                    = "Shared PDB (103)",
  hom30_cov80_union_pdb_2026           = "Homology 30% (99)",
  hom30_uniprot_or_rcsb_union_pdb_2026 = "Union 30% (98)"
)

con_keep <- c("Delta(50) - Delta(20)", "LR_L1 - LR_L0 (Y5) @ K=20", "LR_all5 - Sf @ K=20")
con_facets <- c(
  "Delta(50) - Delta(20)"     = 'Delta(50) * " \u2212 " * Delta(20)',
  "LR_L1 - LR_L0 (Y5) @ K=20" = '"LR (+" * italic(D)[5] * ") \u2212 conf. (" * italic(K) * "=20)"',
  "LR_all5 - Sf @ K=20"       = '"LR (all-5) \u2212 " * italic(S)[f] * " (" * italic(K) * "=20)"'
)

df_b <- hom_con %>%
  filter(scheme_id %in% sch_order, contrast %in% con_keep) %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    sch_lbl  = factor(sch_labels[scheme_id], levels = rev(unname(sch_labels[sch_order]))),
    con_lbl  = factor(con_facets[contrast], levels = unname(con_facets[con_keep]))
  )

# Transparent boundary callout for MSA clustering Homology 30% crossing zero
cl_h30 <- df_b %>%
  filter(mode == "clustering", scheme_id == "hom30_cov80_union_pdb_2026", contrast == "Delta(50) - Delta(20)") %>%
  mutate(lbl = sprintf("Hom. 30%%: [%s, +%s]", fmt_minus(ci95_lo, 3), sprintf("%.2f", ci95_hi)))

sch_cols   <- c("Shared PDB (103)" = PAL$s5, "Homology 30% (99)" = PAL$lr_all5, "Union 30% (98)" = PAL$deepsets)
sch_shapes <- c("Shared PDB (103)" = 15, "Homology 30% (99)" = 16, "Union 30% (98)" = 17)
pd_b <- position_dodge(width = 0.62)

p_b <- ggplot(df_b, aes(x = point_est, y = mode_lbl, colour = sch_lbl, shape = sch_lbl)) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.56, position = pd_b) +
  geom_point(size = 1.85, position = pd_b) +
  geom_text(
    data = cl_h30,
    aes(x = 0.04, y = 0.48, label = lbl),
    inherit.aes = FALSE,
    hjust = 0, family = "Helvetica", fontface = "bold", size = 1.82, colour = PAL$lr_all5
  ) +
  facet_wrap(~ con_lbl, nrow = 1, scales = "free_x", labeller = label_parsed) +
  scale_colour_manual(values = sch_cols, breaks = unname(sch_labels[sch_order])) +
  scale_shape_manual(values = sch_shapes, breaks = unname(sch_labels[sch_order])) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 4), labels = label_minus(), expand = expansion(mult = c(0.10, 0.14))) +
  scale_y_discrete(expand = expansion(add = c(0.65, 0.50))) +
  labs(
    title    = "Homology-isolated robustness (30% seq. identity)",
    subtitle = "Sensitivity of key estimates to homology grouping",
    x        = "Paired hit difference (95% CI)",
    y        = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(10, "pt"),
    axis.text.y   = element_text(face = "bold", colour = "#1F2328"),
    strip.text    = element_text(size = 6.7, face = "bold", colour = "#111111"),
    plot.margin   = margin(5, 6, 4, 14)
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# Assemble Fig 6 (190 x 106 mm)
fig6 <- (p_a + p_b + plot_layout(widths = c(0.84, 1.36))) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme()

save_pub_figure(fig6, "fig06_robustness_and_boundary_audits", width_mm = 190, height_mm = 106)
