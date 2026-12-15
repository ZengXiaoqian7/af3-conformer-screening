#!/usr/bin/env Rscript
# Figure 5: Supervised hit advantage decays with budget while low-confidence risk filtering persists.
# Unified visual direction across ALL 4 panels: > 0 consistently favours the supervised model over S_f.
#   - Panel a: Hit advantage at K = 20 and K = 50 (model - S_f; > 0 = more dual-state hits)
#   - Panel b: Cross-budget change in hit advantage (Delta_50 - Delta_20; < 0 = smaller advantage at K = 50)
#   - Panel c: Hit advantage at K = 80 (model - S_f; > 0 = more hits; all 8 CIs cross zero)
#   - Panel d: Avoided low-confidence unhit slots at K = 80 (S_f - model on G=0 & pTM_2nd<0.5; > 0 = more slots avoided)

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))

sr_tbl <- read_csv(file.path(TBL_DIR, "budget_supervised_decay_and_risk_bootstrap_B10000.csv"), show_col_types = FALSE)

mode_rev_levels <- rev(unname(MODE_LABELS[MODE_ORDER]))
pd_y <- position_dodge(width = 0.52)

mod_cols   <- c(LR = PAL$lr_all5, DS = PAL$deepsets)
mod_shapes <- c(LR = 16, DS = 18)
mod_sizes  <- c(LR = 2.1, DS = 2.55)
mod_lbls   <- c(LR = "LR (all-5) vs. S\u208f", DS = "Deep Sets vs. S\u208f")
mod_exprs  <- c(
  LR = expression("LR (all-5) vs. " * italic(S)[f]),
  DS = expression("Deep Sets vs. " * italic(S)[f])
)

# --- Panel a: Supervised hit advantage over S_f at K = 20 vs K = 50 (model - S_f) ---
df_a <- sr_tbl %>%
  filter(
    family == "supervised_advantage_cross_budget",
    K %in% c("20", "50"),
    contrast %in% c("LR_all5_minus_Sf", "DeepSets_minus_Sf")
  ) %>%
  mutate(
    mode_lbl = factor(MODE_LABELS[mode], levels = mode_rev_levels),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    mod_key  = factor(ifelse(contrast == "LR_all5_minus_Sf", "LR", "DS"), levels = c("DS", "LR"))
  )

p_a <- ggplot(df_a, aes(x = point_est, y = mode_lbl, colour = mod_key, shape = mod_key)) +
  annotate("rect", xmin = 0, xmax = Inf, ymin = -Inf, ymax = Inf, fill = "#F4F8FA", alpha = 0.70) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.62, position = pd_y) +
  geom_point(aes(size = mod_key), position = pd_y) +
  facet_wrap(~ K_lbl, nrow = 1, labeller = label_parsed) +
  scale_colour_manual(values = mod_cols, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_shape_manual(values = mod_shapes, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_size_manual(values = mod_sizes, guide = "none") +
  scale_x_continuous(breaks = seq(-1, 5, by = 2), labels = label_minus(1)) +
  coord_cartesian(xlim = c(-1.35, 5.45)) +
  labs(
    title    = expression(bold("Supervised hit advantage, ") * bolditalic(A)[bolditalic(m)] * bold("(") * bolditalic(K) * bold(")")),
    subtitle = expression("Defined as " * italic(A)[italic(m)](italic(K)) == italic(H)[italic(m)](italic(K)) * " \u2212 " * italic(H)[italic(S)[f]](italic(K)) * " (> 0 favours model)"),
    x        = expression("Dual-state hits, " * italic(A)[italic(m)](italic(K)) * " (95% CI)"),
    y        = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(10, "pt"),
    axis.text.y = element_text(face = "bold", colour = "#1F2328")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel b: Change in supervised hit advantage (K = 50 minus K = 20) ---
df_b <- sr_tbl %>%
  filter(
    family == "supervised_advantage_cross_budget",
    K == "50_minus_20",
    contrast %in% c("LR_all5_minus_Sf_Delta50_minus_20", "DeepSets_minus_Sf_Delta50_minus_20")
  ) %>%
  mutate(
    mode_lbl = factor(MODE_LABELS[mode], levels = mode_rev_levels),
    mod_key  = factor(ifelse(grepl("^LR_all5", contrast), "LR", "DS"), levels = c("DS", "LR")),
    val_lbl  = ifelse(ci95_hi < 0, fmt_signed(point_est, 2), "")
  )

p_b <- ggplot(df_b, aes(x = point_est, y = mode_lbl, colour = mod_key, shape = mod_key)) +
  annotate("rect", xmin = -Inf, xmax = 0, ymin = -Inf, ymax = Inf, fill = "#F6F7FA", alpha = 0.85) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.62, position = pd_y) +
  geom_point(aes(size = mod_key), position = pd_y) +
  geom_text(
    aes(x = ci95_lo - 0.12, label = val_lbl),
    position = pd_y, hjust = 1, size = 2.05, family = "Helvetica", fontface = "bold", show.legend = FALSE
  ) +
  scale_colour_manual(values = mod_cols, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_shape_manual(values = mod_shapes, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_size_manual(values = mod_sizes, guide = "none") +
  scale_x_continuous(breaks = seq(-5, 1, by = 1), labels = label_minus(1)) +
  coord_cartesian(xlim = c(-5.75, 1.05)) +
  labs(
    title    = "Change in hit advantage (50 vs. 20)",
    subtitle = "Negative values indicate smaller advantage at K = 50",
    x        = expression("Advantage change, " * italic(A)[italic(m)](50) * " \u2212 " * italic(A)[italic(m)](20) * " (95% CI)"),
    y        = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "none",
    axis.text.y     = element_blank(),
    axis.ticks.y    = element_line(colour = PAL$axis_col),
    plot.margin     = margin(5, 6, 4, 22),
    plot.title      = element_text(margin = margin(l = 4, b = 3)),
    plot.subtitle   = element_text(margin = margin(l = 4, b = 4))
  )

# --- Panel c: High-budget (K = 80) Hit advantage (FLIPPED to model - S_f so > 0 = supervised advantage!) ---
df_c <- sr_tbl %>%
  filter(
    family == "hit_vs_low_confidence_risk_paired",
    K == "80",
    metric == "expected_hits",
    contrast %in% c("Sf_minus_LR_all5", "Sf_minus_DeepSets")
  ) %>%
  mutate(
    mode_lbl   = factor(MODE_LABELS[mode], levels = mode_rev_levels),
    mod_key    = factor(ifelse(contrast == "Sf_minus_LR_all5", "LR", "DS"), levels = c("DS", "LR")),
    # Flip sign strictly from (S_f - model) to (model - S_f)
    m_pt       = -point_est,
    m_lo       = -ci95_hi,
    m_hi       = -ci95_lo,
    val_lbl    = ifelse(mode == "clustering" & mod_key == "LR", fmt_signed(m_pt, 2), "")
  )

p_c <- ggplot(df_c, aes(x = m_pt, y = mode_lbl, colour = mod_key, shape = mod_key)) +
  annotate("rect", xmin = 0, xmax = Inf, ymin = -Inf, ymax = Inf, fill = "#F4F8FA", alpha = 0.70) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = m_lo, xmax = m_hi), linewidth = 0.62, position = pd_y) +
  geom_point(aes(size = mod_key), position = pd_y) +
  geom_text(
    aes(x = m_lo - 0.08, label = val_lbl),
    position = pd_y, hjust = 1, size = 2.05, family = "Helvetica", fontface = "bold", show.legend = FALSE
  ) +
  scale_colour_manual(values = mod_cols, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_shape_manual(values = mod_shapes, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_size_manual(values = mod_sizes, guide = "none") +
  scale_x_continuous(breaks = seq(-1.5, 1.5, by = 0.5), labels = label_minus(0.5)) +
  coord_cartesian(xlim = c(-1.72, 1.62)) +
  labs(
    title    = expression(bold("Hit advantage at ") * bolditalic(K) * bold(" = 80")),
    subtitle = "All 8 intervals span zero (exploratory)",
    x        = expression("Dual-state hits, " * italic(A)[italic(m)](80) * " (95% CI)"),
    y        = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "none",
    axis.text.y = element_text(face = "bold", colour = "#1F2328")
  )

# --- Panel d: High-budget (K = 80) Avoided low-confidence unhit slots (S_f - model; > 0 = supervised advantage!) ---
df_d <- sr_tbl %>%
  filter(
    family == "hit_vs_low_confidence_risk_paired",
    K == "80",
    metric == "expected_G0_and_low_pTM_slots",
    contrast %in% c("Sf_minus_LR_all5", "Sf_minus_DeepSets")
  ) %>%
  mutate(
    mode_lbl = factor(MODE_LABELS[mode], levels = mode_rev_levels),
    mod_key  = factor(ifelse(contrast == "Sf_minus_LR_all5", "LR", "DS"), levels = c("DS", "LR")),
    val_lbl  = ifelse(mod_key == "LR", fmt_signed(point_est, 2), "")
  )

p_d <- ggplot(df_d, aes(x = point_est, y = mode_lbl, colour = mod_key, shape = mod_key)) +
  annotate("rect", xmin = 0, xmax = Inf, ymin = -Inf, ymax = Inf, fill = "#EEF8F6", alpha = 0.85) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.62, position = pd_y) +
  geom_point(aes(size = mod_key), position = pd_y) +
  geom_text(
    aes(x = ci95_hi + 0.20, label = val_lbl),
    position = pd_y, hjust = 0, size = 2.1, family = "Helvetica", fontface = "bold", show.legend = FALSE
  ) +
  scale_colour_manual(values = mod_cols, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_shape_manual(values = mod_shapes, labels = mod_exprs, breaks = c("LR", "DS")) +
  scale_size_manual(values = mod_sizes, guide = "none") +
  scale_x_continuous(breaks = seq(0, 10, by = 2), labels = label_minus(1)) +
  coord_cartesian(xlim = c(-0.35, 11.65)) +
  labs(
    title    = expression(bold("Low-confidence unhit slots avoided at ") * bolditalic(K) * bold(" = 80")),
    subtitle = expression("Event: " * italic(G) == 0 * " \u2227 pTM"["2nd"] * " < 0.5 (positive favours model)"),
    x        = expression("Avoided risk slots, " * italic(S)[f] * " \u2212 model (95% CI)"),
    y        = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "none",
    axis.text.y     = element_blank(),
    axis.ticks.y    = element_line(colour = PAL$axis_col),
    plot.margin     = margin(5, 6, 4, 22),
    plot.title      = element_text(margin = margin(l = 4, b = 3)),
    plot.subtitle   = element_text(margin = margin(l = 4, b = 4))
  )

# Assemble clean 2x2 grid (190 x 136 mm)
fig5 <- ((p_a + p_b + plot_layout(widths = c(1.12, 1.0))) /
         (p_c + p_d + plot_layout(widths = c(1.0, 1.12)))) +
  plot_layout(heights = c(1.08, 1.0)) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme()

save_pub_figure(fig5, "fig05_supervised_decay_and_risk_filtering", width_mm = 190, height_mm = 136)
