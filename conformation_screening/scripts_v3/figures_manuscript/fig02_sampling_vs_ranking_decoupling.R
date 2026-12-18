#!/usr/bin/env Rscript
# Figure 2 (v3.2, Act 1): Asymmetric 2x2 decoupling of sampling failure vs ranking loss with single-protein distributions.
#   - Panel a: 4-way decoupling across all 4 AF3 modes (no right-side summary text column).
#   - Panel b: Conditional dual-state retention (1+2, r1+rand4, 1+5, 1+far) overlaying real individual-protein
#       distributions (Default, n = 42 positive proteins) beneath 4-mode pLDDT trajectories and Default pTM/-PAE.
#   - Panel c: External AFsample3 5-candidate replication (n = 334, 95% CI error bars, no bar-top numbers).
#   - Panel d: External 1,000-model full-pool Top-k retention curve (95% CI ribbons, outlined markers, no curve text).

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))

dec_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_01_failure_decoupling_4way.csv"), show_col_types = FALSE)
lad_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_01_cumulative_coverage_and_ladder.csv"), show_col_types = FALSE)
pb_tbl  <- read_csv(file.path(V3_TBL_DIR, "v3_02_protein_state_confidence_bias.csv"), show_col_types = FALSE)
ext_5c  <- read_csv(file.path(V3_TBL_DIR, "v3_01_external_afsample3_5cand.csv"), show_col_types = FALSE)
ext_fp  <- read_csv(file.path(V3_TBL_DIR, "v3_01_external_afsample3_fullpool_topk.csv"), show_col_types = FALSE)

# --- Panel a: 4-way decoupling (clean 0-100% stacked horizontal bars, zero text wall) ---
df_a <- dec_tbl %>%
  filter(rank_metric == "pLDDT", top_k == 2) %>%
  mutate(mode_lbl = factor_mode(mode, reverse = TRUE)) %>%
  select(
    mode_lbl,
    `Dual (Top-2)`     = dual_retained_e2e_rate,
    `Dual lost`        = dual_lost_e2e_rate,
    `Single-state`     = single_state_only_rate,
    `Neither`          = neither_state_rate
  ) %>%
  pivot_longer(-mode_lbl, names_to = "cat", values_to = "rate") %>%
  mutate(
    pct = 100 * rate,
    cat = factor(cat, levels = rev(c("Dual (Top-2)", "Dual lost", "Single-state", "Neither")))
  )

cat_cols <- c(
  "Dual (Top-2)" = PAL$sage,
  "Dual lost"    = PAL$brick,
  "Single-state" = "#CFD5DC",
  "Neither"      = "#ECEFF2"
)

p_a <- ggplot(df_a, aes(y = mode_lbl, x = pct, fill = cat)) +
  geom_col(width = 0.56, colour = "#333333", linewidth = 0.22) +
  scale_fill_manual(values = cat_cols, breaks = c("Dual (Top-2)", "Dual lost", "Single-state", "Neither")) +
  scale_x_continuous(breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
  coord_cartesian(xlim = c(0, 100), expand = FALSE) +
  labs(title = "Sampling vs. Top-2 ranking", x = "Share of 5-candidate groups (%)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 8, 4, 4)
  ) +
  guides(fill = guide_legend(nrow = 2))

# --- Panel b: Single-protein jittered distributions (Default, n=42) + 4-mode pLDDT + Default pTM/-PAE ---
strat_b <- c("1+2", "r1+rand4", "1+5", "1+far")

df_b_ind <- pb_tbl %>%
  filter(mode == "vanilla", G_cnt >= 1) %>%
  select(uniprot_id, `1+2` = cond_12, `r1+rand4` = cond_r1_rand4, `1+5` = cond_15, `1+far` = cond_far) %>%
  pivot_longer(-uniprot_id, names_to = "strat", values_to = "val") %>%
  mutate(
    strat_f = factor(strat, levels = strat_b),
    pct     = 100 * val
  )

df_b_modes <- lad_tbl %>%
  filter(rank_metric == "pLDDT", strategy %in% strat_b) %>%
  mutate(
    series  = factor_mode(mode),
    strat_f = factor(strategy, levels = strat_b),
    pct     = 100 * cond_retention
  )

df_b_altmet <- lad_tbl %>%
  filter(mode == "vanilla", rank_metric %in% c("pTM", "neg_PAE"), strategy %in% strat_b) %>%
  mutate(
    series  = factor(c(pTM = "Default (pTM)", neg_PAE = "Default (\u2212PAE)")[rank_metric], levels = c("Default (pTM)", "Default (\u2212PAE)")),
    strat_f = factor(strategy, levels = strat_b),
    pct     = 100 * cond_retention
  )

df_b_all <- bind_rows(
  df_b_modes %>% select(strat_f, pct, series) %>% mutate(ltype = "solid"),
  df_b_altmet %>% select(strat_f, pct, series) %>% mutate(ltype = "dashed")
) %>%
  mutate(
    series = factor(
      series,
      levels = c("Default", "MSA masking", "MSA subsampling", "MSA clustering", "Default (pTM)", "Default (\u2212PAE)")
    )
  )

ser_cols <- c(
  "Default"          = PAL$steel,
  "MSA masking"      = PAL$sky,
  "MSA subsampling"  = PAL$sage,
  "MSA clustering"   = PAL$plum,
  "Default (pTM)"    = PAL$brick,
  "Default (\u2212PAE)" = PAL$ochre
)
ser_shapes <- c(
  "Default"          = 21,
  "MSA masking"      = 24,
  "MSA subsampling"  = 22,
  "MSA clustering"   = 23,
  "Default (pTM)"    = 21,
  "Default (\u2212PAE)" = 24
)

top4_ref <- lad_tbl %>%
  filter(mode == "vanilla", rank_metric == "pLDDT", strategy == "Top-4 (1..4)") %>%
  pull(cond_retention) * 100

set.seed(2026)
p_b <- ggplot() +
  geom_hline(yintercept = top4_ref, linetype = "dotted", colour = "#6E7580", linewidth = 0.42) +
  geom_jitter(
    data = df_b_ind,
    aes(x = strat_f, y = pct),
    width = 0.16, height = 0, colour = "#8B95A1", alpha = 0.30, size = 1.25, shape = 16
  ) +
  geom_line(
    data = df_b_all,
    aes(x = strat_f, y = pct, group = series, colour = series, linetype = ltype),
    linewidth = 0.65
  ) +
  geom_point(
    data = df_b_all,
    aes(x = strat_f, y = pct, fill = series, shape = series),
    colour = "#1F2328", size = 2.15, stroke = 0.38
  ) +
  annotate("text", x = 0.56, y = top4_ref + 3.6, label = "Top-4", hjust = 0, family = "Helvetica", size = 1.85, colour = "#555B65") +
  scale_colour_manual(values = ser_cols) +
  scale_fill_manual(values = ser_cols) +
  scale_shape_manual(values = ser_shapes) +
  scale_linetype_identity() +
  scale_y_continuous(limits = c(-2, 104), breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(title = "Conditional dual-state retention (G = 1)", x = "Retained 2-structure pair", y = "Dual-state retention (%)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(plot.margin = margin(4, 5, 4, 8)) +
  guides(
    colour = guide_legend(nrow = 2, override.aes = list(linetype = c("solid", "solid", "solid", "solid", "dashed", "dashed"))),
    fill   = guide_legend(nrow = 2),
    shape  = guide_legend(nrow = 2)
  )

# --- Panel c: External AFsample3 5-candidate replication (n = 334, clean bars + CIs where available, no text stickers) ---
df_c <- ext_5c %>%
  filter(subset == "pooled_334_333comp") %>%
  select(
    method,
    `1+2`      = cond_12,
    `r1+rand4` = cond_r1_rand4,
    `Top-4`    = cond_cum_top4,
    `1+5`      = cond_15,
    lo_12      = cond_12_ci95_lo,
    hi_12      = cond_12_ci95_hi,
    lo_15      = cond_15_ci95_lo,
    hi_15      = cond_15_ci95_hi
  ) %>%
  pivot_longer(c(`1+2`, `r1+rand4`, `Top-4`, `1+5`), names_to = "strat", values_to = "ret") %>%
  mutate(
    strat = factor(strat, levels = c("1+2", "r1+rand4", "Top-4", "1+5")),
    pct   = 100 * ret,
    lo    = case_when(strat == "1+2" ~ 100 * lo_12, strat == "1+5" ~ 100 * lo_15, TRUE ~ NA_real_),
    hi    = case_when(strat == "1+2" ~ 100 * hi_12, strat == "1+5" ~ 100 * hi_15, TRUE ~ NA_real_),
    meth  = factor(method, levels = c("AF3vanilla", "AFsample3"))
  )

ext_cols <- c("AF3vanilla" = PAL$steel, "AFsample3" = PAL$brick)
pd_c <- position_dodge(width = 0.68)

p_c <- ggplot(df_c, aes(x = strat, y = pct, fill = meth)) +
  geom_col(position = pd_c, width = 0.58, colour = "#22262C", linewidth = 0.25, alpha = 0.88) +
  geom_errorbar(
    data = df_c %>% filter(!is.na(lo)),
    aes(ymin = lo, ymax = hi),
    position = pd_c, width = 0.16, linewidth = 0.42, colour = "#22262C"
  ) +
  scale_fill_manual(values = ext_cols) +
  scale_y_continuous(limits = c(0, 92), breaks = seq(0, 80, by = 20), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
  labs(title = "External 5-candidate (n = 334)", x = "Selection strategy", y = "Dual-state retention (%)") +
  theme_structbio() +
  theme(
    legend.position      = c(0.04, 0.95),
    legend.justification = c(0, 1),
    plot.margin          = margin(4, 8, 4, 4)
  )

# --- Panel d: External 1,000-model full-pool Top-k curve (95% CI ribbons, outlined markers, zero text stickers) ---
k_show <- c(1, 2, 5, 10, 20, 50, 1000)
df_d <- ext_fp %>%
  filter(subset == "pooled_334_333comp", top_k %in% k_show) %>%
  mutate(
    k_f  = factor(as.character(top_k), levels = as.character(k_show)),
    ret  = 100 * cond_retention_of_fp1000,
    lo   = 100 * cond_ret_ci95_lo,
    hi   = 100 * cond_ret_ci95_hi,
    meth = factor(method, levels = c("AF3vanilla", "AFsample3"))
  )

p_d <- ggplot(df_d, aes(x = k_f, y = ret, group = meth, colour = meth, fill = meth, shape = meth)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.14, colour = NA) +
  geom_line(linewidth = 0.72) +
  geom_point(colour = "#1F2328", size = 2.25, stroke = 0.40) +
  scale_colour_manual(values = ext_cols) +
  scale_fill_manual(values = ext_cols) +
  scale_shape_manual(values = c("AF3vanilla" = 21, "AFsample3" = 24)) +
  scale_y_continuous(limits = c(-2, 104), breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(title = "External 1,000-model Top-k", x = "Top-k models kept (by pLDDT)", y = "Dual-state targets retained (%)") +
  theme_structbio() +
  theme(
    legend.position      = c(0.04, 0.95),
    legend.justification = c(0, 1),
    plot.margin          = margin(4, 5, 4, 8)
  )

# Asymmetric 2x2 composition (186 x 134 mm)
row1 <- p_a + p_b + plot_layout(widths = c(0.86, 1.28))
row2 <- p_c + p_d + plot_layout(widths = c(0.86, 1.28))

fig2 <- (row1 / row2) +
  plot_layout(heights = c(1.06, 0.94)) +
  plot_annotation(tag_levels = "a") &
  patchwork_journal_theme()

save_pub_figure(fig2, "fig02_sampling_vs_ranking_decoupling", width_mm = 186, height_mm = 134)
