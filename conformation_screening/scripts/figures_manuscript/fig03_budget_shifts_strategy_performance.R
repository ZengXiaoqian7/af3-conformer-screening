#!/usr/bin/env Rscript
# Figure 3: Budget shifts relative strategy performance via a 2x2 ranking-selection interaction.
# Elevates the controlled 2x2 experiment (MSA masking) as the centerpiece visual proof, followed
# by 4-mode decomposition consistency, within-fold budget curves, and fixed-dodge paired shifts.

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))

wf_curves <- read_csv(file.path(TBL_DIR, "budget_within_fold_curves.csv"), show_col_types = FALSE)
boot_tbl  <- read_csv(file.path(TBL_DIR, "budget_crossing_bootstrap_B10000.csv"), show_col_types = FALSE)
sign_json <- fromJSON(file.path(TBL_DIR, "budget_sign_flip_descriptive.json"))

# --- Panel a: Centerpiece controlled 2x2 four-cell hits in MSA masking (K = 20 vs K = 50) ---
m_cells <- wf_curves %>%
  filter(
    mode == "afsample2",
    K %in% c(20, 50),
    strategy_id %in% c("A_S5_r5", "C_S5_far", "B_Sf_r5", "D_Sf_far")
  ) %>%
  mutate(
    rank_f   = factor(ifelse(strategy_id %in% c("A_S5_r5", "C_S5_far"), "S5", "Sf"), levels = c("Sf", "S5")),
    target_f = factor(ifelse(strategy_id %in% c("A_S5_r5", "B_Sf_r5"), "r5", "far"), levels = c("r5", "far")),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    cell_tag = case_when(
      strategy_id == "A_S5_r5"  ~ "A",
      strategy_id == "B_Sf_r5"  ~ "B",
      strategy_id == "C_S5_far" ~ "C",
      strategy_id == "D_Sf_far" ~ "D"
    ),
    # Relative fill within each K so K=20 and K=50 both show clear contrast
    rel_val = ave(expected_hits, K, FUN = function(z) (z - min(z)) / max(1e-9, max(z) - min(z))),
    val_txt = sprintf("%.2f", expected_hits),
    is_hi   = rel_val > 0.65
  )

# Exact two-path averages for MSA masking directly from bootstrap table
m_decomp <- boot_tbl %>%
  filter(
    mode == "afsample2",
    family == "S5_vs_Sf",
    K %in% c("20", "50"),
    contrast %in% c("TwoPathAvg_Ranking", "TwoPathAvg_Selection", "Delta_D_minus_A")
  ) %>%
  select(K, contrast, point_est) %>%
  pivot_wider(names_from = contrast, values_from = point_est) %>%
  mutate(
    K_lbl = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    summ  = sprintf(
      "Rank %s  \u00b7  Sel. %s\nNet \u0394 = %s",
      fmt_signed(TwoPathAvg_Ranking, 2),
      fmt_signed(TwoPathAvg_Selection, 2),
      fmt_signed(Delta_D_minus_A, 2)
    )
  )

p_a <- ggplot(m_cells, aes(x = target_f, y = rank_f, fill = rel_val)) +
  geom_tile(colour = "white", linewidth = 1.6, width = 0.92, height = 0.88) +
  geom_text(
    aes(label = cell_tag, colour = ifelse(is_hi, "#D9E4F2", "#555B65")),
    nudge_x = -0.34, nudge_y = 0.29,
    family = "Helvetica", fontface = "bold", size = 2.05
  ) +
  geom_text(
    aes(label = val_txt, colour = ifelse(is_hi, "#FFFFFF", "#1F2328")),
    family = "Helvetica", fontface = "bold", size = 3.2
  ) +
  geom_text(
    data = m_decomp,
    aes(x = 1.5, y = 0.16, label = summ),
    inherit.aes = FALSE,
    family = "Helvetica", fontface = "bold", size = 2.02, colour = "#2B3038", lineheight = 1.15
  ) +
  facet_wrap(~ K_lbl, nrow = 1, labeller = label_parsed) +
  scale_colour_identity() +
  scale_fill_gradient(low = "#EDF2F7", high = PAL$lr_all5, guide = "none") +
  scale_x_discrete(labels = c(r5 = expression("Review " * italic(r)[5]), far = "Review far"), position = "top") +
  scale_y_discrete(labels = c(S5 = expression("Rank " * italic(S)[5]), Sf = expression("Rank " * italic(S)[f]))) +
  coord_cartesian(ylim = c(-0.18, 2.52), clip = "off") +
  labs(
    title = "Controlled 2\u00d72 experiment (MSA masking)",
    subtitle = "Expected hits (colour scaled within each budget)",
    x = NULL, y = NULL
  ) +
  theme_nature() +
  theme(
    axis.line       = element_blank(),
    axis.ticks      = element_blank(),
    axis.text.x.top = element_text(size = 6.9, face = "bold", colour = "#1F2328", margin = margin(b = 2)),
    axis.text.y     = element_text(size = 7.2, face = "bold", colour = "#1F2328"),
    strip.placement = "outside",
    strip.text      = element_text(size = 7.8, face = "bold", colour = "#111111", margin = margin(b = 5)),
    panel.spacing   = unit(10, "pt"),
    plot.margin     = margin(5, 8, 4, 5)
  )

# --- Panel b: Two-path ranking vs selection decomposition across all 4 modes ---
df_b_bars <- boot_tbl %>%
  filter(
    family == "S5_vs_Sf",
    K %in% c("20", "50"),
    contrast %in% c("TwoPathAvg_Ranking", "TwoPathAvg_Selection")
  ) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    comp_lbl = factor(
      ifelse(contrast == "TwoPathAvg_Ranking", "Ranking effect", "Selection effect"),
      levels = c("Ranking effect", "Selection effect")
    )
  )

df_b_tot <- boot_tbl %>%
  filter(family == "S5_vs_Sf", K %in% c("20", "50"), contrast == "Delta_D_minus_A") %>%
  mutate(
    mode_lbl = factor_mode(mode),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50"))
  )

df_b_int <- boot_tbl %>%
  filter(family == "S5_vs_Sf", K %in% c("20", "50"), contrast == "Interaction_I_(D-B)-(C-A)") %>%
  mutate(
    mode_lbl = factor_mode(mode),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    int_lbl  = paste0("italic(I)==", sprintf('"%s"', fmt_signed(point_est, 2)))
  )

p_b <- ggplot() +
  geom_hline(yintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_col(
    data = df_b_bars,
    aes(x = mode_lbl, y = point_est, fill = comp_lbl),
    position = position_dodge(width = 0.64),
    width = 0.56, colour = NA, alpha = 0.90
  ) +
  geom_errorbar(
    data = df_b_bars,
    aes(x = mode_lbl, ymin = ci95_lo, ymax = ci95_hi, group = comp_lbl),
    position = position_dodge(width = 0.64),
    width = 0.14, linewidth = 0.36, colour = "#2B3038"
  ) +
  geom_point(
    data = df_b_tot,
    aes(x = mode_lbl, y = point_est, shape = "Net Delta"),
    colour = "#111111", fill = PAL$sf, size = 2.05, stroke = 0.55
  ) +
  geom_text(
    data = df_b_int,
    aes(x = mode_lbl, y = 1.34, label = int_lbl),
    parse = TRUE, family = "Helvetica", size = 1.88, colour = "#4B515C"
  ) +
  facet_wrap(~ K_lbl, nrow = 1, labeller = label_parsed) +
  scale_fill_manual(values = c("Ranking effect" = PAL$s5, "Selection effect" = PAL$lr_l1)) +
  scale_shape_manual(values = c("Net Delta" = 23), labels = c("Net Delta" = expression("Net " * Delta(italic(K))))) +
  scale_y_continuous(limits = c(-1.68, 1.48), breaks = seq(-1.5, 1.5, by = 0.5), labels = label_minus(0.5)) +
  labs(
    title = "Four-mode ranking vs. selection decomposition",
    x = NULL,
    y = "Hit contribution (95% CI)"
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(10, "pt"),
    axis.text.x = element_text(size = 6.5, angle = 26, hjust = 1, vjust = 1),
    plot.margin = margin(5, 6, 4, 10)
  ) +
  guides(fill = guide_legend(nrow = 1, order = 1), shape = guide_legend(nrow = 1, order = 2))

# --- Panel c: Within-fold expected hits curves across K = 0..107 (toned-down sign-flip) ---
strat_map <- c(
  A_S5_r5           = "S5",
  D_Sf_far          = "Sf",
  LR_all5_far       = "LR_all5",
  DeepSets_ens3_far = "DeepSets",
  random_exact_far  = "Random"
)
df_c <- wf_curves %>%
  filter(strategy_id %in% names(strat_map)) %>%
  mutate(
    mode_lbl  = factor_mode(mode),
    strat_lbl = factor(strat_map[strategy_id], levels = c("S5", "Sf", "LR_all5", "DeepSets", "Random"))
  )

# Toned-down descriptive crossing marker (no loud red rings implying universal threshold)
flip_df <- tibble(
  mode = MODE_ORDER,
  flip_K = sapply(MODE_ORDER, function(m) as.numeric(sub("^K=([0-9]+).*", "\\1", sign_json[[m]]$S5_vs_Sf_first_sign_flip)))
) %>%
  mutate(mode_lbl = factor_mode(mode)) %>%
  left_join(
    wf_curves %>% filter(strategy_id == "D_Sf_far") %>% select(mode, K, flip_y = expected_hits),
    by = c("mode", "flip_K" = "K")
  )

strat_exprs <- c(
  S5       = expression(italic(S)[5] * " (rank 5)"),
  Sf       = expression(italic(S)[f] * " (most distant)"),
  LR_all5  = "LR (all-5)",
  DeepSets = "Deep Sets",
  Random   = "Random order (far)"
)
strat_cols <- c(S5 = PAL$s5, Sf = PAL$sf, LR_all5 = PAL$lr_all5, DeepSets = PAL$deepsets, Random = "#9AA0A8")
strat_ltypes <- c(S5 = "solid", Sf = "solid", LR_all5 = "solid", DeepSets = "solid", Random = "22")
strat_lw <- c(S5 = 0.72, Sf = 0.80, LR_all5 = 0.64, DeepSets = 0.64, Random = 0.46)

p_c <- ggplot(df_c, aes(x = K, y = expected_hits, colour = strat_lbl, linetype = strat_lbl, linewidth = strat_lbl)) +
  geom_vline(xintercept = c(20, 50), colour = "#D5DAE1", linewidth = 0.35, linetype = "dotted") +
  geom_line(lineend = "round") +
  geom_point(
    data = flip_df,
    aes(x = flip_K, y = flip_y),
    inherit.aes = FALSE,
    shape = 21, size = 1.45, stroke = 0.45, fill = "white", colour = "#555B65"
  ) +
  facet_wrap(~ mode_lbl, nrow = 2) +
  scale_colour_manual(values = strat_cols, labels = strat_exprs) +
  scale_linetype_manual(values = strat_ltypes, labels = strat_exprs) +
  scale_linewidth_manual(values = strat_lw, labels = strat_exprs) +
  scale_x_continuous(breaks = c(0, 20, 50, 80, 107), limits = c(0, 108), expand = c(0.02, 0.03)) +
  scale_y_continuous(breaks = seq(0, 16, by = 4), limits = c(0, 17.2), expand = c(0.02, 0)) +
  labs(
    title = "Within-fold budget curves",
    x = expression("Review budget, " * italic(K) * " (proteins)"),
    y = "Expected dual-state hits"
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(9, "pt"),
    plot.margin = margin(5, 8, 4, 5)
  ) +
  guides(
    colour = guide_legend(nrow = 2, override.aes = list(linewidth = 0.85)),
    linetype = guide_legend(nrow = 2),
    linewidth = "none"
  )

# --- Panel d: Cross-budget shift across all 4 modes (FIXED 3-group dodge alignment!) ---
df_d <- boot_tbl %>%
  filter(
    family == "S5_vs_Sf",
    (K %in% c("20", "50") & contrast == "Delta_D_minus_A") |
      (K == "50_minus_20" & contrast == "CrossBudget_Delta50_minus_Delta20")
  ) %>%
  mutate(
    mode_lbl   = factor_mode(mode, reverse = TRUE),
    metric_lbl = factor(
      case_when(
        K == "20"          ~ "Delta20",
        K == "50"          ~ "Delta50",
        K == "50_minus_20" ~ "Shift"
      ),
      levels = c("Shift", "Delta50", "Delta20")
    ),
    # Pass ALL 3 groups to geom_text with empty strings for non-Shift rows -> EXACT vertical dodge!
    shift_lbl  = ifelse(metric_lbl == "Shift", fmt_signed(point_est, 2), "")
  )

d_cols   <- c(Delta20 = PAL$s5, Delta50 = PAL$s5_far, Shift = PAL$sf)
d_shapes <- c(Delta20 = 16, Delta50 = 15, Shift = 18)
d_exprs  <- c(
  Delta20 = expression(Delta(20)),
  Delta50 = expression(Delta(50)),
  Shift   = expression(Delta(50) * " \u2212 " * Delta(20))
)
pd_d <- position_dodge(width = 0.62)

p_d <- ggplot(df_d, aes(x = point_est, y = mode_lbl, colour = metric_lbl, shape = metric_lbl)) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.62, position = pd_d) +
  geom_point(aes(size = metric_lbl), position = pd_d) +
  geom_text(
    aes(x = ci95_hi + 0.08, label = shift_lbl),
    position = pd_d,
    hjust = 0, size = 2.25, family = "Helvetica", fontface = "bold", show.legend = FALSE
  ) +
  scale_colour_manual(values = d_cols, labels = d_exprs, breaks = c("Delta20", "Delta50", "Shift")) +
  scale_shape_manual(values = d_shapes, labels = d_exprs, breaks = c("Delta20", "Delta50", "Shift")) +
  scale_size_manual(values = c(Delta20 = 1.9, Delta50 = 1.85, Shift = 2.55), guide = "none") +
  scale_x_continuous(breaks = seq(-1.5, 2.0, by = 0.5), labels = label_minus(0.5)) +
  coord_cartesian(xlim = c(-1.68, 2.58)) +
  labs(
    title = expression(bold("Budget shifts relative performance (") * bolditalic(S)[bold(f)] * bold(" vs. ") * bolditalic(S)[bold(5)] * bold(")")),
    x = expression("Paired hit difference, " * Delta(italic(K)) * " (95% CI)"),
    y = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    axis.text.y = element_text(face = "bold", colour = "#1F2328"),
    plot.margin = margin(5, 6, 4, 12)
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# Assemble Fig 3 (190 x 154 mm): Top row = 2x2 mechanism centerpiece, Bottom row = curves + paired shift
top_row <- p_a + p_b + plot_layout(widths = c(0.92, 1.28))
bot_row <- free(p_c, side = "l") + p_d + plot_layout(widths = c(1.16, 1.04))
fig3 <- (top_row / bot_row) +
  plot_layout(heights = c(0.98, 1.12)) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme()

save_pub_figure(fig3, "fig03_budget_shifts_strategy_performance", width_mm = 190, height_mm = 154)
