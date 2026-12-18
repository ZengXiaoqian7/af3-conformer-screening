#!/usr/bin/env Rscript
# Figure 4 (v3.2, Act 3): False-diversity tails, zero-training nonlinear quality gating, and D=0 zero-trap.
#   - Panel a: Left: Top-10% high-D_far false-diversity rates (G=0 & pTM<0.5, no bar stickers);
#       Right: Quantitative Cliff's delta effect-size lollipop comparing pTM vs MolProbity (replaces text column).
#   - Panel b: Global K=20 Hits vs Low-pTM Risk trajectory (DQ_p0..p5, FloorPower_p4, TierGate 0.50/0.60/0.70,
#       LR_all5, DeepSets) across 4 modes, single clean bottom shared legend.
#   - Panel c: Left: Multiplicative D=0 zero-trap at K=80 (subtle zero markers at Tier(0.50)/Tier(0.70));
#       Right: Positive gating sensitivity (1+far - 1+5) across gates at K=20, in-panel legend.

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))

tail_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_03_diversity_tail_and_continuous_quality.csv"), show_col_types = FALSE)
gate_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_03_gating_family_summary.csv"), show_col_types = FALSE)
fvr_tbl  <- read_csv(file.path(V3_TBL_DIR, "v3_03_far_vs_r5_gating_sensitivity.csv"), show_col_types = FALSE)

# --- Panel a1: Cross-protein Top-10% high-D_far rates (G=0 & pTM<0.5, zero bar stickers) ---
df_a_raw <- tail_tbl %>%
  filter(comparison == "cross_protein_D_tail") %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    g0_pct   = 100 * as.numeric(G0_rate_a),
    ptm_pct  = 100 * as.numeric(low_pTM05_rate_a)
  )

df_a1 <- df_a_raw %>%
  select(mode_lbl, `Non-dual (G = 0)` = g0_pct, `pTM < 0.5` = ptm_pct) %>%
  pivot_longer(-mode_lbl, names_to = "metric", values_to = "pct") %>%
  mutate(metric = factor(metric, levels = c("Non-dual (G = 0)", "pTM < 0.5")))

p_a1 <- ggplot(df_a1, aes(y = mode_lbl, x = pct, fill = metric)) +
  geom_col(position = position_dodge(width = 0.64), width = 0.56, colour = "#22262C", linewidth = 0.22, alpha = 0.90) +
  scale_fill_manual(values = c("Non-dual (G = 0)" = PAL$slate, "pTM < 0.5" = PAL$brick)) +
  scale_x_continuous(limits = c(0, 84), breaks = seq(0, 80, by = 20), labels = function(x) paste0(x, "%"), expand = c(0, 0)) +
  labs(
    title = expression("Top-10% high-" * italic(D)[far] * " tail"),
    x     = expression("Share in Top-10% " * italic(D)[far] * " (%)"),
    y     = NULL
  ) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 6, 2, 4)
  )

# --- Panel a2: Cliff's delta effect size (pTM vs MolProbity in Top-10% high-D_far vs bottom-90%) ---
df_a2 <- df_a_raw %>%
  select(mode_lbl, pTM = pTM_cliffs_delta, MolProbity = MP_cliffs_delta) %>%
  pivot_longer(-mode_lbl, names_to = "metric", values_to = "delta") %>%
  mutate(metric = factor(metric, levels = c("pTM", "MolProbity")))

p_a2 <- ggplot(df_a2, aes(x = delta, y = mode_lbl, colour = metric, fill = metric)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = PAL$zero_line, linewidth = 0.38) +
  geom_segment(aes(x = 0, xend = delta, yend = mode_lbl), linewidth = 0.72) +
  geom_point(shape = 21, colour = "#1F2328", size = 2.35, stroke = 0.40) +
  scale_colour_manual(values = c("pTM" = PAL$brick, "MolProbity" = PAL$umber)) +
  scale_fill_manual(values = c("pTM" = PAL$brick, "MolProbity" = PAL$umber)) +
  scale_x_continuous(limits = c(-1.0, 0.85), breaks = c(-0.8, -0.4, 0, 0.4, 0.8), labels = label_minus()) +
  labs(title = "Tail shift effect size", x = "Cliff's \u03b4 (Top-10% vs. rest)", y = NULL) +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    axis.text.y        = element_blank(),
    axis.ticks.y       = element_blank(),
    panel.grid.major.y = element_blank(),
    plot.margin        = margin(4, 5, 2, 4)
  )

# --- Panel b: Global K=20 Hits vs Risk trajectory (DQ_p0..p5 + FloorP4 + Tier 0.50/0.60/0.70 vs ML) ---
df_b_pow <- gate_tbl %>%
  filter(K_ref == 20, method %in% paste0("DQ_p", 0:5)) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    p_lbl    = paste0("p=", sub("DQ_p", "", method))
  ) %>%
  arrange(mode_lbl, method)

df_b_pts <- gate_tbl %>%
  filter(K_ref == 20, method %in% c("FloorPower_p4_eps0.01", "TierGate_q0.50", "TierGate_q0.60", "TierGate_q0.70", "LR_all5", "DeepSets_ens3")) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    disp = factor(
      c(
        FloorPower_p4_eps0.01 = "(D+0.01)Q\u2074",
        TierGate_q0.50        = "Tier (0.50)",
        TierGate_q0.60        = "Tier (0.60)",
        TierGate_q0.70        = "Tier (0.70)",
        LR_all5               = "LR (all-5)",
        DeepSets_ens3         = "Deep Sets"
      )[method],
      levels = c("(D+0.01)Q\u2074", "Tier (0.50)", "Tier (0.60)", "Tier (0.70)", "LR (all-5)", "Deep Sets")
    )
  )

b_fills <- c(
  "(D+0.01)Q\u2074" = PAL$brick,
  "Tier (0.50)"    = PAL$sky,
  "Tier (0.60)"    = "#D9EAEF",
  "Tier (0.70)"    = PAL$sand,
  "LR (all-5)"     = PAL$steel,
  "Deep Sets"      = PAL$sage
)
b_shapes <- c(
  "(D+0.01)Q\u2074" = 23,
  "Tier (0.50)"    = 22,
  "Tier (0.60)"    = 22,
  "Tier (0.70)"    = 25,
  "LR (all-5)"     = 24,
  "Deep Sets"      = 21
)

p_b <- ggplot() +
  geom_path(
    data = df_b_pow,
    aes(x = risk_G0_low_pTM_point, y = global_hits_point, group = mode_lbl),
    colour = "#7E8691", linewidth = 0.65
  ) +
  geom_point(
    data = df_b_pow,
    aes(x = risk_G0_low_pTM_point, y = global_hits_point),
    colour = "#444A52", fill = "white", shape = 21, size = 1.9, stroke = 0.45
  ) +
  geom_text(
    data = df_b_pow %>% filter(method %in% c("DQ_p0", "DQ_p1")),
    aes(x = risk_G0_low_pTM_point, y = global_hits_point - 0.65, label = p_lbl),
    family = "Helvetica", size = 1.72, colour = "#555B65"
  ) +
  geom_text(
    data = df_b_pow %>% filter(method == "DQ_p4"),
    aes(x = risk_G0_low_pTM_point + 0.14, y = global_hits_point + 0.85, label = "p=4"),
    family = "Helvetica", size = 1.75, fontface = "bold", colour = PAL$brick, hjust = 0
  ) +
  geom_point(
    data = df_b_pts,
    aes(x = risk_G0_low_pTM_point, y = global_hits_point, fill = disp, shape = disp),
    colour = "#1F2328", size = 2.30, stroke = 0.40
  ) +
  facet_wrap(~ mode_lbl, nrow = 1, scales = "free_x") +
  scale_fill_manual(values = b_fills) +
  scale_shape_manual(values = b_shapes) +
  scale_y_continuous(limits = c(4.6, 13.0), breaks = seq(6, 12, by = 2)) +
  scale_x_continuous(expand = expansion(mult = c(0.10, 0.12))) +
  labs(title = "Quality gating vs. supervised OOF (K = 20)", x = "Low-confidence false slots per 20 (G = 0 & pTM < 0.5)", y = "Global Hits@20") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.spacing = unit(6, "pt"),
    plot.margin   = margin(4, 5, 4, 4)
  ) +
  guides(fill = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel c1: Pure multiplicative D=0 zero-trap diagnosis at K=80 ---
m_c1 <- c("DQ_p4", "FloorPower_p4_eps0.01", "TierGate_q0.50", "TierGate_q0.70", "LR_all5", "DeepSets_ens3")
m_c1_lbl <- c(
  DQ_p4                 = "D\u00b7Q\u2074",
  FloorPower_p4_eps0.01 = "(D+0.01)Q\u2074",
  TierGate_q0.50        = "Tier(0.50)",
  TierGate_q0.70        = "Tier(0.70)",
  LR_all5               = "LR (all-5)",
  DeepSets_ens3         = "Deep Sets"
)

df_c1 <- gate_tbl %>%
  filter(K_ref == 80, method %in% m_c1) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    m_f      = factor(m_c1_lbl[method], levels = unname(m_c1_lbl[m_c1])),
    zero_lbl = ifelse(risk_G0_low_pTM_point < 0.005, "0", "")
  )

c1_cols <- c(
  "D\u00b7Q\u2074"       = "#E0A49E",
  "(D+0.01)Q\u2074"     = PAL$brick,
  "Tier(0.50)"          = PAL$sky,
  "Tier(0.70)"          = PAL$sand,
  "LR (all-5)"          = PAL$steel,
  "Deep Sets"           = PAL$sage
)

p_c1 <- ggplot(df_c1, aes(x = mode_lbl, y = risk_G0_low_pTM_point, fill = m_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.68, colour = "#22262C", linewidth = 0.20, alpha = 0.92) +
  geom_text(
    aes(label = zero_lbl, y = 0.28),
    position = position_dodge(width = 0.78),
    family = "Helvetica", size = 1.65, colour = "#7A8088", show.legend = FALSE
  ) +
  scale_fill_manual(values = c1_cols) +
  scale_y_continuous(limits = c(0, 9.2), breaks = seq(0, 8, by = 2), expand = c(0, 0)) +
  labs(title = "Multiplicative D = 0 zero-trap (K = 80)", x = NULL, y = "Low-pTM G = 0\nslots (per 80)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    panel.grid.major.x = element_blank(),
    axis.text.x        = element_text(size = 6.5),
    plot.margin        = margin(5, 7, 3, 6)
  ) +
  guides(fill = guide_legend(nrow = 2))

# --- Panel c2: Gating-strength sensitivity of (1+far - 1+5) at K=20 ---
g_ord  <- c("DQ_p0", "DQ_p1", "DQ_p2", "DQ_p4", "FloorPower_p4_eps0.01", "TierGate_q0.70")
g_disp <- c("p=0", "p=1", "p=2", "p=4", "Floor\np=4", "Tier\n0.70")

df_c2 <- fvr_tbl %>%
  filter(K_ref == 20, gating_rule %in% g_ord) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    g_f      = factor(gating_rule, levels = g_ord, labels = g_disp)
  )

p_c2 <- ggplot(df_c2, aes(x = g_f, y = far_minus_r5_point, group = mode_lbl, colour = mode_lbl, fill = mode_lbl, shape = mode_lbl)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = PAL$zero_line, linewidth = 0.40) +
  geom_line(linewidth = 0.68) +
  geom_point(colour = "#1F2328", size = 2.1, stroke = 0.38) +
  scale_colour_manual(values = MODE_COLS) +
  scale_fill_manual(values = MODE_COLS) +
  scale_shape_manual(values = MODE_SHAPES) +
  scale_y_continuous(limits = c(-1.75, 0.95), breaks = seq(-1.5, 0.5, by = 0.5), labels = label_minus()) +
  labs(title = "1+far minus 1+5 across gates (K = 20)", x = "Quality-gating rule", y = "Hits@20 (1+far \u2212 1+5)") +
  theme_structbio() +
  legend_shared_clean() +
  theme(
    axis.text.x = element_text(size = 6.4),
    plot.margin = margin(5, 5, 3, 7)
  ) +
  guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Asymmetric 3-band layout (188 x 150 mm): compact top tail+effect-size, hero middle K=20 trajectory, balanced bottom
top_row <- p_a1 + p_a2 + plot_layout(widths = c(1.18, 0.92))
bot_row <- free(p_c1, side = "l") + p_c2 + plot_layout(widths = c(1.16, 0.94))

fig4 <- (top_row / free(p_b, side = "l") / bot_row) +
  plot_layout(heights = c(0.84, 1.12, 1.04)) +
  plot_annotation(tag_levels = list(c("a", "", "b", "c", "d"))) &
  patchwork_journal_theme()

save_pub_figure(fig4, "fig04_diversity_traps_and_nonlinear_gating", width_mm = 188, height_mm = 150)
