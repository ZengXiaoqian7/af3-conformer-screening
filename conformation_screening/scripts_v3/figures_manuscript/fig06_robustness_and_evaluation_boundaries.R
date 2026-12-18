#!/usr/bin/env Rscript
# Figure 6 (v3.2, Robustness & Evaluation Boundaries):
#   - Panel a: 4-level exact Gotoh BLOSUM62 Smith-Waterman homology sensitivity (103/98/97/86 components)
#       under fixed unstratified constant-fraction component bootstrap across 3 core contrasts.
#   - Panel b: State-assignment margin sensitivity (delta in {0.00, 0.02, 0.05}) across 4 modes.
#   - Panel c: Reference-set completeness (SPCA1 +8IWP across 4 modes; zero bar-end stickers; subtle DDX21 note).
#   - Panel d: Nested geometry LR distance-pair redundancy on independent Within-fold Hits@20 (target Yf) axis.

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))

hom_tbl   <- read_csv(file.path(V3_TBL_DIR, "v3_04_homology_sensitivity_sw.csv"), show_col_types = FALSE)
del_tbl   <- read_csv(file.path(V3_TBL_DIR, "v3_04_delta_threshold_sensitivity.csv"), show_col_types = FALSE)
extra_tbl <- read_csv(file.path(R1_TBL_DIR, "14_extra_states_group_H_and_pairs.csv"), show_col_types = FALSE)
nest_tbl  <- read_csv(file.path(BS_TBL_DIR, "nested_geometry_lr_summary.csv"), show_col_types = FALSE)

# --- Panel a: 4-level exact Gotoh BLOSUM62 Smith-Waterman homology sensitivity ---
reg_ord <- c("pdb_only", "sw30_cov80", "sw30_cov50", "sw25_cov50")
reg_disp <- c(
  pdb_only   = "Shared PDB (103)",
  sw30_cov80 = "SW 30%/80% (98)",
  sw30_cov50 = "SW 30%/50% (97)",
  sw25_cov50 = "SW 25%/50% (86)"
)

df_a <- bind_rows(
  hom_tbl %>% transmute(
    mode, homology_regime,
    contrast = "1+5 \u2212 1+2 (cond. pp)",
    pt = 100 * cond_15_minus_12, lo = 100 * cond_15_minus_12_ci95_lo, hi = 100 * cond_15_minus_12_ci95_hi
  ),
  hom_tbl %>% transmute(
    mode, homology_regime,
    contrast = "D\u00b7Q\u2074 \u2212 D\u00b7Q (global K=20)",
    pt = K20_DQp4_minus_DQp1, lo = K20_DQp4_minus_DQp1_ci95_lo, hi = K20_DQp4_minus_DQp1_ci95_hi
  ),
  hom_tbl %>% transmute(
    mode, homology_regime,
    contrast = "LR (all-5) \u2212 D\u00b7Q\u2074 (global K=20)",
    pt = K20_LRall5_minus_DQp4, lo = K20_LRall5_minus_DQp4_ci95_lo, hi = K20_LRall5_minus_DQp4_ci95_hi
  )
) %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    reg_f    = factor(reg_disp[homology_regime], levels = rev(unname(reg_disp[reg_ord]))),
    con_f    = factor(contrast, levels = c("1+5 \u2212 1+2 (cond. pp)", "D\u00b7Q\u2074 \u2212 D\u00b7Q (global K=20)", "LR (all-5) \u2212 D\u00b7Q\u2074 (global K=20)"))
  )

reg_cols <- c(
  "Shared PDB (103)" = PAL$gray,
  "SW 30%/80% (98)"  = PAL$sky,
  "SW 30%/50% (97)"  = PAL$sage,
  "SW 25%/50% (86)"  = PAL$steel
)
reg_shapes <- c(
  "Shared PDB (103)" = 22,
  "SW 30%/80% (98)"  = 21,
  "SW 30%/50% (97)"  = 24,
  "SW 25%/50% (86)"  = 23
)
pd_a <- position_dodge(width = 0.66)

p_a <- ggplot(df_a, aes(x = pt, y = mode_lbl, colour = reg_f, fill = reg_f, shape = reg_f)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = PAL$zero_line, linewidth = 0.40) +
  geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.50, position = pd_a) +
  geom_point(colour = "#1F2328", size = 1.9, stroke = 0.35, position = pd_a) +
  facet_wrap(~ con_f, nrow = 1, scales = "free_x") +
  scale_colour_manual(values = reg_cols, breaks = unname(reg_disp[reg_ord])) +
  scale_fill_manual(values = reg_cols, breaks = unname(reg_disp[reg_ord])) +
  scale_shape_manual(values = reg_shapes, breaks = unname(reg_disp[reg_ord])) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 4), labels = label_minus(), expand = expansion(mult = c(0.10, 0.12))) +
  labs(title = "Smith\u2013Waterman homology sensitivity", x = "Paired contrast (95% component CI)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing      = unit(8, "pt"),
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 5, 4, 4)
  ) +
  guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel b: State-assignment margin sensitivity (delta in {0.00, 0.02, 0.05}) ---
df_b <- del_tbl %>%
  mutate(
    mode_lbl = factor_mode(mode),
    d_lbl    = factor(sprintf("%.2f", delta), levels = c("0.00", "0.02", "0.05"))
  ) %>%
  select(mode_lbl, d_lbl, `1+2` = cond_12, `r1+rand4` = cond_r1_rand4, `1+5` = cond_15, `1+far` = cond_far) %>%
  pivot_longer(c(`1+2`, `r1+rand4`, `1+5`, `1+far`), names_to = "strat", values_to = "val") %>%
  mutate(
    strat = factor(strat, levels = c("1+far", "1+5", "r1+rand4", "1+2")),
    pct   = 100 * val
  )

st_cols   <- c("1+far" = PAL$brick, "1+5" = PAL$slate, "r1+rand4" = PAL$gray, "1+2" = PAL$steel)
st_shapes <- c("1+far" = 24, "1+5" = 22, "r1+rand4" = 23, "1+2" = 21)

p_b <- ggplot(df_b, aes(x = d_lbl, y = pct, group = strat, colour = strat, fill = strat, shape = strat)) +
  geom_line(linewidth = 0.68) +
  geom_point(colour = "#1F2328", size = 2.0, stroke = 0.36) +
  facet_wrap(~ mode_lbl, nrow = 1) +
  scale_colour_manual(values = st_cols) +
  scale_fill_manual(values = st_cols) +
  scale_shape_manual(values = st_shapes) +
  scale_y_continuous(limits = c(0, 104), breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(title = expression("State-assignment margin (" * italic("\u03b4") * ")"), x = expression("TM-score margin, " * italic("\u03b4")), y = "Conditional retention (%)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing = unit(6, "pt"),
    plot.margin   = margin(4, 5, 4, 4)
  ) +
  guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel c: Reference-set completeness (SPCA1 +8IWP across 4 modes; zero bar-end stickers) ---
df_c <- extra_tbl %>%
  filter(t3_threshold_mode == "primary_t3_gt_0p9", protein_name == "SPCA1") %>%
  mutate(mode_lbl = factor_mode(mode, reverse = TRUE)) %>%
  select(mode_lbl, `Original 2 states` = cov_G_before, `+ 8IWP (3rd state)` = cov_G_ext_after) %>%
  pivot_longer(-mode_lbl, names_to = "ref_set", values_to = "rate") %>%
  mutate(
    pct     = 100 * rate,
    ref_set = factor(ref_set, levels = c("Original 2 states", "+ 8IWP (3rd state)"))
  )

p_c <- ggplot(df_c, aes(y = mode_lbl, x = pct, fill = ref_set)) +
  geom_col(position = position_dodge(width = 0.64), width = 0.56, colour = "#22262C", linewidth = 0.22, alpha = 0.90) +
  annotate(
    "text", x = 79.0, y = 4.18, hjust = 1, vjust = 0.5,
    label = "DDX21 (+6L5N): 0%",
    family = "Helvetica", size = 1.88, fontface = "italic", colour = "#555B65"
  ) +
  scale_fill_manual(values = c("Original 2 states" = PAL$slate, "+ 8IWP (3rd state)" = PAL$sage)) +
  scale_x_continuous(limits = c(0, 82), breaks = seq(0, 75, by = 25), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
  labs(title = "Reference completeness (SPCA1)", x = "Dual-state group coverage (%)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 7, 4, 4)
  )

# --- Panel d: Nested geometry LR distance-pair redundancy (strictly within-fold K=20, target Yf) ---
lv_ord  <- c("L0_conf_0dist", "L1_conf_D5", "L2_conf_4anchor", "L3_conf_10all")
lv_disp <- c("0\n(conf.)", "1\n(+D5)", "4\n(anchor)", "10\n(all)")

df_d <- nest_tbl %>%
  filter(target_label == "Yf", level_id %in% lv_ord) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    lv_f     = factor(level_id, levels = lv_ord, labels = lv_disp)
  )

p_d <- ggplot(df_d, aes(x = lv_f, y = hits_k20, group = mode_lbl, colour = mode_lbl, fill = mode_lbl, shape = mode_lbl)) +
  geom_line(linewidth = 0.68) +
  geom_point(colour = "#1F2328", size = 2.1, stroke = 0.38) +
  scale_colour_manual(values = MODE_COLS) +
  scale_fill_manual(values = MODE_COLS) +
  scale_shape_manual(values = MODE_SHAPES) +
  scale_y_continuous(limits = c(7.35, 10.65), breaks = seq(7.5, 10.5, by = 0.5)) +
  labs(title = "Distance-pair redundancy (LR)", x = "Pairwise TM-distance features", y = "Within-fold Hits@20\n(target Yf)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    axis.text.x = element_text(size = 6.5),
    plot.margin = margin(4, 5, 4, 8)
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Asymmetric 3-band layout (186 x 146 mm)
bot_row <- p_c + p_d + plot_layout(widths = c(1.04, 1.06))
fig6 <- (p_a / free(p_b, side = "l") / bot_row) +
  plot_layout(heights = c(1.04, 0.88, 1.06)) +
  plot_annotation(tag_levels = list(c("a", "b", "c", "d"))) &
  patchwork_journal_theme()

save_pub_figure(fig6, "fig06_robustness_and_evaluation_boundaries", width_mm = 186, height_mm = 146)
