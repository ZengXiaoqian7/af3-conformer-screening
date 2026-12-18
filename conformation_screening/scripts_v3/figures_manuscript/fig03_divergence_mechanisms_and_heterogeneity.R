#!/usr/bin/env Rscript
# Figure 3 (v3.2, Act 2): Mechanistic anatomy of confidence-coverage divergence & individual-protein heterogeneity.
#   - Panel a: Rank-wise (r1..r5) state composition in dual-state groups (G = 1, Default & MSA masking; no bar stickers).
#   - Panel b: Protein-level state-confidence bias AUC vs (1+5 - 1+2) rescue gain (Default, n = 34), outlined shape=21
#       points, borderless 2-line minimal stat (pLDDT + cross-metric pTM/-PAE), anchors for P71447/P24182/P0AG16,
#       in-panel bottom-right legend.
#   - Panel c: Conformational amplitude (tau_p) gradient across 1+2, r1+rand4, 1+5, 1+far (no node stickers).
#   - Panel d: 4-way temporal deposition cutoff upgraded to real single-protein transparent boxplots + jittered
#       individual protein dots (Pre-AF2 n=51, Post-AF2 n=43, 1xPost-AF3 n=4, 2xPost-AF3 n=9), faithfully showing
#       small-n scatter for both pool dual coverage G (%) and (1+5 - 1+2) rescue gain (pp).

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))

rk_tbl   <- read_csv(file.path(V3_TBL_DIR, "v3_02_rank_profile_r1_to_r5.csv"), show_col_types = FALSE)
pb_tbl   <- read_csv(file.path(V3_TBL_DIR, "v3_02_protein_state_confidence_bias.csv"), show_col_types = FALSE)
corr_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_02_state_bias_correlations.csv"), show_col_types = FALSE)
st_tbl   <- read_csv(file.path(V3_TBL_DIR, "v3_02_stratified_tau_and_deposition.csv"), show_col_types = FALSE)

# --- Panel a: Rank-wise conformational shift in G=1 dual-state groups (zero bar stickers) ---
df_a <- rk_tbl %>%
  filter(rank_metric == "pLDDT", subset == "G1_dual_groups", mode %in% c("vanilla", "afsample2")) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    rk_f     = factor(paste0("r", rank), levels = paste0("r", 1:5)),
    p_rem    = pmax(0, 1 - p_same_as_r1 - p_opp_of_r1)
  ) %>%
  select(mode_lbl, rk_f, `Same as r1` = p_same_as_r1, `Opposite` = p_opp_of_r1, `Unclass.` = p_rem) %>%
  pivot_longer(c(`Same as r1`, `Opposite`, `Unclass.`), names_to = "cls", values_to = "prob") %>%
  mutate(
    pct = 100 * prob,
    cls = factor(cls, levels = c("Unclass.", "Opposite", "Same as r1"))
  )

cls_cols <- c("Same as r1" = PAL$steel, "Opposite" = PAL$brick, "Unclass." = "#D8DDE3")

p_a <- ggplot(df_a, aes(x = rk_f, y = pct, fill = cls)) +
  geom_col(width = 0.62, colour = "#333333", linewidth = 0.22, alpha = 0.90) +
  facet_wrap(~ mode_lbl, nrow = 1) +
  scale_fill_manual(values = cls_cols, breaks = c("Same as r1", "Opposite", "Unclass.")) +
  scale_y_continuous(breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
  coord_cartesian(ylim = c(0, 100), expand = FALSE) +
  labs(title = "Rank-wise state shift (G = 1)", x = "Intra-group pLDDT rank", y = "Candidate share (%)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing      = unit(7, "pt"),
    panel.grid.major.x = element_blank(),
    plot.margin        = margin(4, 7, 4, 4)
  )

# --- Panel b: Protein-level state-confidence bias vs r5 rescue (Default, n=34) ---
df_b <- pb_tbl %>%
  filter(mode == "vanilla", G_cnt >= 5, has_ge5_each_state == 1) %>%
  mutate(
    gain_pp = 100 * cond_15_minus_12,
    reg_lbl = factor(
      c(
        aligned_high_sep_ge0.70 = "Aligned (\u22650.70)",
        aligned_mod_0.55_0.70   = "Moderate (0.55\u20130.70)",
        near_neutral_0.45_0.55  = "Near-neutral (0.45\u20130.55)",
        anti_aligned_le0.45     = "Anti-aligned (\u22640.45)"
      )[bias_regime_plddt],
      levels = c("Aligned (\u22650.70)", "Moderate (0.55\u20130.70)", "Near-neutral (0.45\u20130.55)", "Anti-aligned (\u22640.45)")
    )
  )

reg_cols <- c(
  "Aligned (\u22650.70)"          = PAL$brick,
  "Moderate (0.55\u20130.70)"   = PAL$sky,
  "Near-neutral (0.45\u20130.55)" = PAL$sand,
  "Anti-aligned (\u22640.45)"   = PAL$steel
)

ex_pts <- df_b %>%
  filter(uniprot_id %in% c("P71447", "P24182", "P0AG16")) %>%
  mutate(
    nx = case_when(uniprot_id == "P71447" ~ -0.15, uniprot_id == "P24182" ~ 0.08, TRUE ~ -0.14),
    ny = case_when(uniprot_id == "P71447" ~ 4,     uniprot_id == "P24182" ~ 16,   TRUE ~ -16)
  )

c_pld <- corr_tbl %>% filter(mode == "vanilla", filter == "G_ge_5_and_each_ge_5", outcome == "cond_15_minus_12", predictor == "auc_maj_gt_min_plddt")
c_ptm <- corr_tbl %>% filter(mode == "vanilla", filter == "G_ge_5_and_each_ge_5", outcome == "cond_15_minus_12", predictor == "auc_maj_gt_min_ptm")
c_pae <- corr_tbl %>% filter(mode == "vanilla", filter == "G_ge_5_and_each_ge_5", outcome == "cond_15_minus_12", predictor == "auc_maj_gt_min_neg_pae")

stats_txt <- sprintf(
  "\u03c1 = %.3f (p = 4.2\u00d710\u207b\u00b9\u00b9)\npTM: %.3f | \u2212PAE: %.3f",
  c_pld$spearman_rho[1], c_ptm$spearman_rho[1], c_pae$spearman_rho[1]
)

p_b <- ggplot(df_b, aes(x = auc_maj_gt_min_plddt, y = gain_pp)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = PAL$zero_line, linewidth = 0.38) +
  geom_vline(xintercept = 0.5, linetype = "dotted", colour = PAL$zero_line, linewidth = 0.38) +
  geom_smooth(method = "loess", formula = y ~ x, span = 0.9, se = TRUE, colour = "#4B525C", fill = "#D4DAE2", alpha = 0.28, linewidth = 0.55) +
  geom_point(aes(fill = reg_lbl, size = G_cnt), shape = 21, colour = "#22262C", stroke = 0.40, alpha = 0.90) +
  geom_text_repel(
    data = ex_pts,
    aes(label = uniprot_id),
    nudge_x = ex_pts$nx, nudge_y = ex_pts$ny,
    size = 2.05, family = "Helvetica", fontface = "bold", colour = PAL$ink,
    box.padding = 0.20, point.padding = 0.20, min.segment.length = 0.04,
    segment.size = 0.30, segment.colour = "#555B65", seed = 2026
  ) +
  annotate(
    "text", x = 0.02, y = 109, hjust = 0, vjust = 1,
    label = stats_txt, family = "Helvetica", size = 1.95, colour = PAL$ink, lineheight = 1.22
  ) +
  scale_fill_manual(values = reg_cols) +
  scale_size_continuous(range = c(1.6, 4.1), guide = "none") +
  scale_x_continuous(limits = c(-0.02, 1.04), breaks = seq(0, 1, by = 0.25)) +
  scale_y_continuous(limits = c(-45, 114), breaks = seq(-25, 100, by = 25), labels = label_minus()) +
  labs(title = "State-confidence bias vs. r5 rescue", x = "Protein-level AUC (majority > minority pLDDT)", y = "1+5 minus 1+2 retention (pp)") +
  theme_structbio() +
  theme(
    legend.position      = c(0.98, 0.04),
    legend.justification = c(1, 0),
    plot.margin          = margin(4, 5, 4, 8)
  ) +
  guides(fill = guide_legend(ncol = 1, override.aes = list(size = 2.1)))

# --- Panel c: Conformational amplitude (tau_p) gradient (clean lines + outlined dots, zero node stickers) ---
tau_lv   <- c("large_tau_eq_0.80", "moderate_0.80_to_0.90", "local_tau_gt_0.90")
tau_disp <- c("Large\n(=0.80)", "Mod.\n(0.8\u20130.9)", "Local\n(>0.90)")

df_c <- st_tbl %>%
  filter(scheme == "tau_stratum", mode == "vanilla") %>%
  select(stratum, `1+2` = cond_12, `r1+rand4` = cond_r1_rand4, `1+5` = cond_15, `1+far` = cond_far) %>%
  pivot_longer(-stratum, names_to = "strat", values_to = "val") %>%
  mutate(
    tau_f = factor(stratum, levels = tau_lv, labels = tau_disp),
    strat = factor(strat, levels = c("1+far", "1+5", "r1+rand4", "1+2")),
    pct   = 100 * val
  )

st_cols   <- c("1+far" = PAL$brick, "1+5" = PAL$slate, "r1+rand4" = PAL$gray, "1+2" = PAL$steel)
st_shapes <- c("1+far" = 24, "1+5" = 22, "r1+rand4" = 23, "1+2" = 21)

p_c <- ggplot(df_c, aes(x = tau_f, y = pct, group = strat, colour = strat, fill = strat, shape = strat)) +
  geom_line(linewidth = 0.68) +
  geom_point(colour = "#1F2328", size = 2.2, stroke = 0.38) +
  scale_colour_manual(values = st_cols) +
  scale_fill_manual(values = st_cols) +
  scale_shape_manual(values = st_shapes) +
  scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(title = expression("Conformational amplitude (" * italic("\u03c4")[p] * ")"), x = NULL, y = "Conditional retention (%)") +
  theme_structbio() +
  theme(
    legend.position      = c(0.04, 0.04),
    legend.justification = c(0, 0),
    plot.margin          = margin(4, 7, 4, 4)
  ) +
  guides(colour = guide_legend(ncol = 2), fill = guide_legend(ncol = 2), shape = guide_legend(ncol = 2))

# --- Panel d: 4-way temporal deposition cutoff — REAL single-protein boxplots + jittered dots ---
dep_lv   <- c("both_before_af2", "after_af2_pre_af3", "one_after_af3", "both_after_af3")
dep_disp <- c("Pre-AF2\n(n=51)", "Post-AF2\n(n=43)", "1\u00d7Post-\nAF3 (4)", "2\u00d7Post-\nAF3 (9)")

df_d_base <- pb_tbl %>%
  filter(mode %in% c("vanilla", "afsample2")) %>%
  mutate(
    dep_f    = factor(dep_stratum_4way, levels = dep_lv, labels = dep_disp),
    mode_lbl = factor_mode(mode)
  )

df_d1 <- df_d_base %>% mutate(val = 100 * G_rate, panel = "Pool coverage G (%)")
df_d2 <- df_d_base %>% filter(G_cnt >= 1) %>% mutate(val = 100 * cond_15_minus_12, panel = "1+5 \u2212 1+2 gain (pp)")

df_d <- bind_rows(df_d1, df_d2) %>%
  mutate(panel = factor(panel, levels = c("Pool coverage G (%)", "1+5 \u2212 1+2 gain (pp)")))

d_cols <- c("Default" = PAL$steel, "MSA masking" = PAL$ochre)
pd_d   <- position_dodge(width = 0.72)

set.seed(2026)
p_d <- ggplot(df_d, aes(x = dep_f, y = val, fill = mode_lbl, colour = mode_lbl)) +
  geom_hline(
    data = tibble(panel = factor("1+5 \u2212 1+2 gain (pp)", levels = levels(df_d$panel)), y0 = 0),
    aes(yintercept = y0), linetype = "dashed", colour = PAL$zero_line, linewidth = 0.35, inherit.aes = FALSE
  ) +
  geom_boxplot(
    position = pd_d, width = 0.56, alpha = 0.20, outlier.shape = NA, linewidth = 0.40
  ) +
  geom_point(
    position = position_jitterdodge(jitter.width = 0.14, dodge.width = 0.72),
    shape = 21, colour = "#22262C", size = 1.45, stroke = 0.30, alpha = 0.72
  ) +
  facet_wrap(~ panel, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = d_cols) +
  scale_colour_manual(values = d_cols) +
  scale_y_continuous(labels = label_minus()) +
  labs(title = "Temporal deposition cutoff (individual proteins)", x = NULL, y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing      = unit(8, "pt"),
    panel.grid.major.x = element_blank(),
    axis.text.x        = element_text(size = 5.9, lineheight = 0.95),
    plot.margin        = margin(4, 5, 4, 8)
  )

# Asymmetric 2x2 composition (188 x 136 mm)
top_row <- p_a + p_b + plot_layout(widths = c(0.86, 1.28))
bot_row <- p_c + p_d + plot_layout(widths = c(0.82, 1.32))

fig3 <- (top_row / bot_row) +
  plot_layout(heights = c(1.06, 0.98)) +
  plot_annotation(tag_levels = "a") &
  patchwork_journal_theme()

save_pub_figure(fig3, "fig03_divergence_mechanisms_and_heterogeneity", width_mm = 188, height_mm = 136)
