#!/usr/bin/env Rscript
# Figure 4: Single-pair structural distance D_5 information efficiency.
# Explicitly separates:
#   - Panels a-b: Strictly controlled feature ablation (fixed 15 conf. features & r_5 target;
#                 fixed position_dodge alignment on -0.32 label)
#   - Panel c: Cross-workflow theoretical alignment comparison computed over ALL 17 workflows
#              (including LR_L1_far at 167 pairs on the empirical non-dominated frontier in all 4 modes).

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))

nest_sum <- read_csv(file.path(TBL_DIR, "nested_geometry_lr_summary.csv"), show_col_types = FALSE)
nest_con <- read_csv(file.path(TBL_DIR, "nested_geometry_lr_paired_contrasts.csv"), show_col_types = FALSE)
pair_tbl <- read_csv(file.path(TBL_DIR, "theoretical_alignment_budget_table.csv"), show_col_types = FALSE)

# --- Panel a: Controlled feature ablation L0 -> L3 (fixed 15 conf. features, r_5 target) ---
lvl_order <- c("L0_conf_0dist", "L1_conf_D5", "L2_conf_4anchor", "L3_conf_10all")
lvl_short <- c(L0_conf_0dist = "L0\n(0)", L1_conf_D5 = "L1\n(1)", L2_conf_4anchor = "L2\n(4)", L3_conf_10all = "L3\n(10)")

df_a <- nest_sum %>%
  filter(target_label == "Y5") %>%
  select(mode, level_id, hits_k20, hits_k50) %>%
  pivot_longer(cols = c(hits_k20, hits_k50), names_to = "K_tag", values_to = "hits") %>%
  mutate(
    mode_lbl = factor_mode(mode),
    lvl_lbl  = factor(lvl_short[level_id], levels = unname(lvl_short[lvl_order])),
    K_lbl    = factor(ifelse(K_tag == "hits_k20", "italic(K) == 20", "italic(K) == 50"), levels = c("italic(K) == 20", "italic(K) == 50"))
  )

p_a <- ggplot(df_a, aes(x = lvl_lbl, y = hits, group = mode_lbl, colour = mode_lbl, shape = mode_lbl)) +
  annotate("rect", xmin = 1.62, xmax = 2.38, ymin = -Inf, ymax = Inf, fill = "#EEF7FA", alpha = 0.85) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 2.05) +
  facet_wrap(~ K_lbl, nrow = 1, scales = "free_y", labeller = label_parsed) +
  scale_colour_manual(values = MODE_COLS) +
  scale_shape_manual(values = MODE_SHAPES) +
  scale_y_continuous(expand = expansion(mult = c(0.07, 0.10))) +
  labs(
    title = expression(bold("Controlled feature ablation (") * bolditalic(r)[bold(5)] * bold(" target)")),
    x = "Nested LR level (distance pairs)",
    y = "Expected dual-state hits"
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(10, "pt")
  ) +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# --- Panel b: Direct paired contrasts L1 - L0 vs L3 - L1 (FIXED 2-group dodge!) ---
df_b <- nest_con %>%
  filter(target_label == "Y5", grepl("^L1_minus_L0|^L3_minus_L1", contrast)) %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    K_lbl    = factor(paste0("italic(K) == ", K), levels = c("italic(K) == 20", "italic(K) == 50")),
    con_lbl  = factor(ifelse(grepl("^L1_minus_L0", contrast), "L1_L0", "L3_L1"), levels = c("L3_L1", "L1_L0")),
    # Pass ALL rows so position_dodge aligns -0.32 dead-center on the brown L3-L1 bar!
    neg_lbl  = ifelse(con_lbl == "L3_L1" & ci95_hi < 0, fmt_signed(point_est, 2), "")
  )

x_lo_b <- min(-1.55, min(df_b$ci95_lo) - 0.78)
x_hi_b <- max(4.10, max(df_b$ci95_hi) + 0.25)

con_cols   <- c(L1_L0 = PAL$lr_l1, L3_L1 = PAL$lr_l3)
con_shapes <- c(L1_L0 = 16, L3_L1 = 15)
con_exprs  <- c(
  L1_L0 = expression("L1 \u2212 L0 (+1 pair " * italic(D)[5] * ")"),
  L3_L1 = expression("L3 \u2212 L1 (+9 extra pairs)")
)
pd_b <- position_dodge(width = 0.56)

p_b <- ggplot(df_b, aes(x = point_est, y = mode_lbl, colour = con_lbl, shape = con_lbl)) +
  geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.42, linetype = "dashed") +
  geom_linerange(aes(xmin = ci95_lo, xmax = ci95_hi), linewidth = 0.62, position = pd_b) +
  geom_point(size = 2.0, position = pd_b) +
  geom_text(
    aes(x = ci95_lo - 0.10, label = neg_lbl),
    position = pd_b, hjust = 1, size = 2.1, family = "Helvetica", fontface = "bold", show.legend = FALSE
  ) +
  facet_wrap(~ K_lbl, nrow = 1, labeller = label_parsed) +
  scale_colour_manual(values = con_cols, labels = con_exprs, breaks = c("L1_L0", "L3_L1")) +
  scale_shape_manual(values = con_shapes, labels = con_exprs, breaks = c("L1_L0", "L3_L1")) +
  scale_x_continuous(breaks = c(-1, 0, 1, 2, 3, 4), labels = label_minus(1)) +
  coord_cartesian(xlim = c(x_lo_b, x_hi_b), clip = "off") +
  labs(
    title = "Paired distance increments",
    x = "Paired hit difference (95% CI)",
    y = NULL
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    panel.spacing = unit(11, "pt"),
    axis.text.y = element_text(face = "bold", colour = "#1F2328")
  ) +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# --- Panel c: Cross-workflow comparison over ALL 17 workflows (exact empirical Pareto frontier!) ---
df_c_all <- pair_tbl %>%
  filter(K == 20) %>%
  mutate(mode_lbl = factor_mode(mode))

stopifnot(nrow(df_c_all) == 68) # 4 modes x 17 workflows verified!

# Compute exact empirical non-dominated Pareto envelope strictly across ALL 17 workflows per mode
pareto_17 <- df_c_all %>%
  arrange(mode_lbl, total_unique_pairs, desc(expected_hits)) %>%
  group_by(mode_lbl) %>%
  mutate(prev_max = lag(cummax(expected_hits), default = -Inf)) %>%
  filter(expected_hits > prev_max + 1e-12) %>%
  ungroup()

# Highlighted key workflows (including LR_L1_far at 167 pairs on the 17-workflow frontier!)
hl_map <- c(
  gapQ5_r5          = "gapQ5",
  LR_L0_r5          = "LR_L0",
  LR_L0_far         = "LR_L0_far",
  S5_r5             = "S5",
  LR_L1_r5          = "LR_L1",
  LR_L1_far         = "LR_L1_far",
  Sf_far            = "Sf",
  LR_pair_far       = "LR_pair",
  DeepSets_ens3_far = "DeepSets",
  LR_all5_far       = "LR_all5"
)

df_c_hl <- df_c_all %>%
  filter(workflow_id %in% names(hl_map)) %>%
  mutate(wf_key = factor(hl_map[workflow_id], levels = unname(hl_map)))

df_c_other <- df_c_all %>%
  filter(!workflow_id %in% names(hl_map))

df_c_lbl <- df_c_hl %>%
  filter(workflow_id %in% c("LR_L1_r5", "DeepSets_ens3_far", "LR_all5_far")) %>%
  mutate(
    expr_lbl = case_when(
      workflow_id == "LR_L1_r5"          ~ 'bold("LR (+") * bolditalic(D)[bold(5)] * bold(")")',
      workflow_id == "DeepSets_ens3_far" ~ 'bold("Deep Sets")',
      workflow_id == "LR_all5_far"       ~ 'bold("LR (all-5)")'
    ),
    ny = case_when(
      workflow_id == "LR_L1_r5"          ~ 0.56,
      workflow_id == "DeepSets_ens3_far" ~ 0.48,
      workflow_id == "LR_all5_far"       ~ -0.54
    )
  )

wf_cols <- c(
  gapQ5     = PAL$gray,
  LR_L0     = PAL$lr_l0,
  LR_L0_far = "#5EB4A2",
  S5        = PAL$s5,
  LR_L1     = PAL$lr_l1,
  LR_L1_far = "#1C8FB0",
  Sf        = PAL$sf,
  LR_pair   = PAL$lr_l3,
  DeepSets  = PAL$deepsets,
  LR_all5   = PAL$lr_all5
)
wf_shapes <- c(
  gapQ5     = 4,
  LR_L0     = 21,
  LR_L0_far = 24,
  S5        = 1,
  LR_L1     = 16,
  LR_L1_far = 23,
  Sf        = 2,
  LR_pair   = 15,
  DeepSets  = 18,
  LR_all5   = 17
)
wf_sizes <- c(
  gapQ5     = 1.85,
  LR_L0     = 2.1,
  LR_L0_far = 2.0,
  S5        = 1.9,
  LR_L1     = 2.55,
  LR_L1_far = 2.05,
  Sf        = 2.0,
  LR_pair   = 2.1,
  DeepSets  = 2.8,
  LR_all5   = 2.4
)
wf_exprs <- c(
  gapQ5     = expression("gap \u00d7 " * italic(Q)[5] * " (0)"),
  LR_L0     = "LR conf. (0)",
  LR_L0_far = "LR conf. \u2192 far (80)",
  S5        = expression(italic(S)[5] * " (107)"),
  LR_L1     = expression("LR (+" * italic(D)[5] * ") (107)"),
  LR_L1_far = expression("LR (+" * italic(D)[5] * ") \u2192 far (167)"),
  Sf        = expression(italic(S)[f] * " (428)"),
  LR_pair   = "LR pair (428)",
  DeepSets  = "Deep Sets (749)",
  LR_all5   = "LR all-5 (1,070)"
)

p_c <- ggplot() +
  # Empirical non-dominated Pareto envelope computed over ALL 17 workflows
  geom_line(
    data = pareto_17,
    aes(x = total_unique_pairs, y = expected_hits, group = mode_lbl),
    colour = "#B9C2CD", linewidth = 0.58, linetype = "dashed"
  ) +
  # Remaining 7 non-highlighted workflows shown honestly as muted dots (all 17 represented!)
  geom_point(
    data = df_c_other,
    aes(x = total_unique_pairs, y = expected_hits),
    colour = PAL$muted_pt, shape = 16, size = 1.45, alpha = 0.85
  ) +
  geom_point(
    data = df_c_hl,
    aes(x = total_unique_pairs, y = expected_hits, colour = wf_key, fill = wf_key, shape = wf_key, size = wf_key),
    stroke = 0.60
  ) +
  geom_text_repel(
    data = df_c_lbl,
    aes(x = total_unique_pairs, y = expected_hits, label = expr_lbl, colour = wf_key),
    parse = TRUE, family = "Helvetica", size = 1.95,
    box.padding = 0.24, point.padding = 0.28, min.segment.length = 0.15,
    segment.size = 0.24, segment.alpha = 0.55, seed = 42, show.legend = FALSE,
    nudge_y = df_c_lbl$ny
  ) +
  facet_wrap(~ mode_lbl, nrow = 1) +
  scale_x_continuous(
    trans  = "sqrt",
    breaks = c(0, 107, 428, 749, 1070),
    labels = c("0", "107", "428", "749", "1,070"),
    limits = c(0, 1220),
    expand = c(0.05, 0.04)
  ) +
  scale_y_continuous(limits = c(6.4, 11.95), breaks = seq(7, 11, by = 1)) +
  scale_colour_manual(values = wf_cols, labels = wf_exprs) +
  scale_fill_manual(values = wf_cols, labels = wf_exprs) +
  scale_shape_manual(values = wf_shapes, labels = wf_exprs) +
  scale_size_manual(values = wf_sizes, guide = "none") +
  labs(
    title = expression(bold("Cross-workflow theoretical pair comparison at ") * bolditalic(K) * bold(" = 20")),
    subtitle = "Empirical Pareto envelope computed across all 17 workflows (grey dots: other dominated workflows)",
    x = expression("Theoretical unique candidate pairs (square-root scale; " * italic(N) == 107 * " proteins)"),
    y = expression("Expected hits at " * italic(K) == 20)
  ) +
  theme_nature() +
  theme(
    legend.position = "bottom",
    legend.justification = "left",
    legend.box.spacing = unit(3, "pt"),
    panel.spacing = unit(11, "pt"),
    axis.text.x = element_text(size = 6.1, angle = 30, hjust = 1)
  ) +
  guides(
    colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(size = 2.2)),
    fill   = guide_legend(nrow = 2, byrow = TRUE),
    shape  = guide_legend(nrow = 2, byrow = TRUE)
  )

# Assemble Fig 4 (190 x 146 mm)
top_row <- p_a + p_b + plot_layout(widths = c(1.00, 1.22))
fig4 <- (top_row / free(p_c, side = "l")) +
  plot_layout(heights = c(0.98, 1.16)) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme()

save_pub_figure(fig4, "fig04_single_pair_information_efficiency", width_mm = 190, height_mm = 146)
