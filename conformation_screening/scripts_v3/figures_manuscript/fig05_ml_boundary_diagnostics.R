#!/usr/bin/env Rscript
# Figure 5 (v3.2, Act 4): Clean 2x2 methodological boundary diagnostics for supervised screening.
#   - Panel a: Within-protein macro AUROC inversion (raw D_far > all ML & nonlinear gating, in-panel legend).
#   - Panel b: Within-protein permutation decomposition of Hits@20 gain over random (zero bar-end percentage stickers).
#   - Panel c: Pseudo-replication leakage AP dumbbells (standard in-panel legend; DeepSets epochs in caption).
#   - Panel d: 10-seed component-isolated fold retraining spread of LR vs zero-training D*Q^4 (in-panel legend).

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))

auc_tbl  <- read_csv(file.path(V3_TBL_DIR, "v3_04_within_protein_auroc.csv"), show_col_types = FALSE)
perm_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_04_ability_AB_permutation.csv"), show_col_types = FALSE)
cons_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_04_ml_boundary_consolidated.csv"), show_col_types = FALSE)
ret_tbl  <- read_csv(file.path(V3_TBL_DIR, "v3_04_multiseed_retrain_variance.csv"), show_col_types = FALSE)
gate_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_03_gating_family_summary.csv"), show_col_types = FALSE)

# --- Panel a: Within-protein macro AUROC inversion (min_pos = 1) ---
m_keep <- c("D_far", "DQ_p4", "LR_all5", "HGBDT_all5", "DeepSets_ens3")
m_disp <- c(
  D_far         = "Raw D_far",
  DQ_p4         = "D\u00b7Q\u2074",
  LR_all5       = "LR (all-5)",
  HGBDT_all5    = "HGBDT",
  DeepSets_ens3 = "Deep Sets"
)

df_a <- auc_tbl %>%
  filter(min_pos == 1, method %in% m_keep) %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    m_f      = factor(m_disp[method], levels = rev(unname(m_disp[m_keep])))
  )

a_cols <- c(
  "Raw D_far"  = PAL$brick,
  "D\u00b7Q\u2074" = PAL$slate,
  "LR (all-5)" = PAL$steel,
  "HGBDT"      = PAL$umber,
  "Deep Sets"  = PAL$sage
)
a_shapes <- c(
  "Raw D_far"  = 23,
  "D\u00b7Q\u2074" = 22,
  "LR (all-5)" = 24,
  "HGBDT"      = 25,
  "Deep Sets"  = 21
)

a_labels <- c(
  "Raw D_far"  = expression("Raw " * italic(D)[far]),
  "D\u00b7Q\u2074" = expression(italic(D) %.% italic(Q)^4),
  "LR (all-5)" = "LR (all-5)",
  "HGBDT"      = "HGBDT",
  "Deep Sets"  = "Deep Sets"
)

pd_a <- position_dodge(width = 0.66)

p_a <- ggplot(df_a, aes(x = macro_auroc, y = mode_lbl, colour = m_f, fill = m_f, shape = m_f)) +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.55, position = pd_a) +
  geom_point(colour = "#1F2328", size = 2.05, stroke = 0.36, position = pd_a) +
  scale_colour_manual(values = a_cols, breaks = unname(m_disp[m_keep]), labels = a_labels) +
  scale_fill_manual(values = a_cols, breaks = unname(m_disp[m_keep]), labels = a_labels) +
  scale_shape_manual(values = a_shapes, breaks = unname(m_disp[m_keep]), labels = a_labels) +
  scale_x_continuous(limits = c(0.75, 0.96), breaks = seq(0.75, 0.95, by = 0.05)) +
  labs(title = "Within-protein macro AUROC", x = "Macro AUROC (95% component CI)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 7, 4, 4)
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# --- Panel b: Within-protein permutation decomposition at global K=20 (zero bar stickers) ---
df_b_long <- perm_tbl %>%
  filter(K_ref == 20, method %in% c("DQ_p4", "LR_all5", "DeepSets_ens3")) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    m_lbl    = factor(c(DQ_p4 = "D\u00b7Q\u2074", LR_all5 = "LR", DeepSets_ens3 = "DeepSets")[method], levels = c("DeepSets", "LR", "D\u00b7Q\u2074"))
  ) %>%
  select(mode_lbl, m_lbl, `Cross-protein prior` = cross_protein_prior_gain, `Within-protein discrim.` = within_protein_discrim_gain) %>%
  pivot_longer(c(`Cross-protein prior`, `Within-protein discrim.`), names_to = "comp", values_to = "gain") %>%
  mutate(comp = factor(comp, levels = c("Within-protein discrim.", "Cross-protein prior")))

p_b <- ggplot(df_b_long, aes(y = m_lbl, x = gain, fill = comp)) +
  geom_col(width = 0.56, colour = "#22262C", linewidth = 0.22, alpha = 0.90) +
  facet_wrap(~ mode_lbl, nrow = 2, ncol = 2) +
  scale_fill_manual(
    values = c("Cross-protein prior" = PAL$steel, "Within-protein discrim." = PAL$sky),
    breaks = c("Cross-protein prior", "Within-protein discrim.")
  ) +
  scale_x_continuous(limits = c(0, 10.3), breaks = seq(0, 10, by = 2), expand = c(0, 0)) +
  labs(title = "Permutation split of Hits@20 gain", x = "Hits@20 gain over random", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing.x    = unit(11, "pt"),
    panel.spacing.y    = unit(7, "pt"),
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 5, 4, 7)
  )

# --- Panel c: Pseudo-replication leakage AP dumbbells (clean in-panel legend, zero right text wall) ---
df_c <- cons_tbl %>%
  mutate(mode_lbl = factor_mode(mode, reverse = TRUE)) %>%
  select(
    mode_lbl,
    LR_comp = leak_LR_comp_iso_AP,
    LR_rand = leak_LR_random_row_AP,
    HG_comp = leak_HGBDTmed_comp_iso_AP,
    HG_rand = leak_HGBDTmed_random_row_AP
  )

df_c_seg <- bind_rows(
  df_c %>% transmute(mode_lbl, y_pos = as.numeric(mode_lbl) + 0.14, x0 = HG_comp, x1 = HG_rand, model = "HGBDT-med"),
  df_c %>% transmute(mode_lbl, y_pos = as.numeric(mode_lbl) - 0.14, x0 = LR_comp, x1 = LR_rand, model = "LR (all-5)")
) %>%
  mutate(model = factor(model, levels = c("HGBDT-med", "LR (all-5)")))

df_c_pts <- bind_rows(
  df_c_seg %>% transmute(y_pos, x = x0, model, split = "Component-iso."),
  df_c_seg %>% transmute(y_pos, x = x1, model, split = "Random-row")
) %>%
  mutate(split = factor(split, levels = c("Component-iso.", "Random-row")))

p_c <- ggplot() +
  geom_segment(
    data = df_c_seg,
    aes(x = x0, xend = x1, y = y_pos, yend = y_pos, colour = model),
    linewidth = 0.78
  ) +
  geom_point(
    data = df_c_pts %>% filter(split == "Component-iso."),
    aes(x = x, y = y_pos, fill = model, shape = split),
    colour = "#1F2328", size = 2.25, stroke = 0.40
  ) +
  geom_point(
    data = df_c_pts %>% filter(split == "Random-row"),
    aes(x = x, y = y_pos, colour = model, shape = split),
    fill = "white", size = 2.25, stroke = 0.65
  ) +
  scale_colour_manual(values = c("HGBDT-med" = PAL$brick, "LR (all-5)" = PAL$steel)) +
  scale_fill_manual(values = c("HGBDT-med" = PAL$brick, "LR (all-5)" = PAL$steel), guide = "none") +
  scale_shape_manual(values = c("Component-iso." = 21, "Random-row" = 21)) +
  scale_x_continuous(limits = c(0.64, 1.01), breaks = seq(0.65, 1.00, by = 0.10)) +
  scale_y_continuous(breaks = 1:4, labels = levels(df_c$mode_lbl), limits = c(0.55, 4.45)) +
  labs(title = "Pseudo-replication leakage", x = "Weighted Average Precision (AP)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 7, 4, 4)
  ) +
  guides(
    colour = guide_legend(nrow = 1, override.aes = list(shape = 16, size = 2.0)),
    shape  = guide_legend(nrow = 1, override.aes = list(fill = c("#333333", "white"), colour = "#333333"))
  )

# --- Panel d: 10-seed fold retraining spread (LR_pair & LR_all5) vs zero-training DQ_p4 (global K=20) ---
dq4_ref <- gate_tbl %>%
  filter(K_ref == 20, method == "DQ_p4") %>%
  transmute(mode_lbl = factor_mode(mode, reverse = TRUE), dq4_hits = global_hits_point)

df_d <- ret_tbl %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    m_lbl    = factor(c(LR_pair = "LR (pair)", LR_all5 = "LR (all-5)")[model], levels = c("LR (all-5)", "LR (pair)"))
  )

pd_d <- position_dodge(width = 0.48)

p_d <- ggplot(df_d, aes(x = K20_mean, y = mode_lbl, colour = m_lbl, fill = m_lbl)) +
  geom_linerange(aes(xmin = K20_min, xmax = K20_max), linewidth = 0.68, position = pd_d) +
  geom_point(shape = 21, colour = "#1F2328", size = 2.15, stroke = 0.38, position = pd_d) +
  geom_point(
    data = dq4_ref,
    aes(x = dq4_hits, y = mode_lbl, fill = "D\u00b7Q\u2074 (zero-train)"),
    inherit.aes = FALSE, shape = 23, colour = "#1F2328", size = 2.55, stroke = 0.42
  ) +
  scale_colour_manual(
    values = c("D\u00b7Q\u2074 (zero-train)" = PAL$brick, "LR (all-5)" = PAL$steel, "LR (pair)" = PAL$umber),
    guide  = "none"
  ) +
  scale_fill_manual(
    values = c("D\u00b7Q\u2074 (zero-train)" = PAL$brick, "LR (all-5)" = PAL$steel, "LR (pair)" = PAL$umber),
    breaks = c("D\u00b7Q\u2074 (zero-train)", "LR (all-5)", "LR (pair)")
  ) +
  scale_x_continuous(limits = c(8.85, 11.95), breaks = seq(9.0, 11.5, by = 0.5)) +
  labs(title = "10-seed fold retraining (K = 20)", x = "Global Hits@20", y = NULL) +
  theme_structbio() +
  theme(
    legend.position      = c(0.03, 0.05),
    legend.justification = c(0, 0),
    panel.grid.major.y   = element_blank(),
    plot.margin          = margin(4, 5, 4, 7)
  ) +
  guides(fill = guide_legend(ncol = 1, override.aes = list(shape = c(23, 21, 21), size = 2.1)))

# Clean balanced 2x2 layout (186 x 130 mm)
top_row <- p_a + p_b + plot_layout(widths = c(0.96, 1.14))
bot_row <- p_c + p_d + plot_layout(widths = c(1.04, 1.06))

fig5 <- (top_row / bot_row) +
  plot_layout(heights = c(1.06, 0.94)) +
  plot_annotation(tag_levels = "a") &
  patchwork_journal_theme()

save_pub_figure(fig5, "fig05_ml_boundary_diagnostics", width_mm = 186, height_mm = 130)
