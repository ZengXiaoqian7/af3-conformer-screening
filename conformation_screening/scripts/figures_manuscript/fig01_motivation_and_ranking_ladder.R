#!/usr/bin/env Rscript
# Figure 1: Biological motivation, real 5-candidate ensemble, and conditional retention ladder.
# Addresses:
#   - P71447 (beta-PGM) crystal vs. selected AF3 open/closed 3D hinge overlay + key C-alpha distances
#   - Real P24182 (seed 148) 5-candidate cards with 4-decimal pLDDT (no rounding tie) & post-hoc state note
#   - Explicit denominator (pool dual-state coverage G = 1, protein-equal-weight; Default 2,704/21,400 = 12.64%)
#     visually linked to conditional dual-state retention ladder (1+2 -> 1+5 -> 1+far, protein-equal-weight)

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))
suppressPackageStartupMessages({
  library(png)
  library(grid)
})

# Load 100% frozen data
st_json  <- fromJSON(file.path(TBL_DIR, "structural_case_and_zip_audit.json"))
cand_tbl <- read_csv(file.path(TBL_DIR, "structural_real_divergence_cases_candidates.csv"), show_col_types = FALSE)
rl_tbl   <- read_csv(file.path(R1_TBL_DIR, "05_ranking_ladder_summary.csv"), show_col_types = FALSE)

# --- Panel a: P71447 (beta-PGM) crystal vs. selected AF3 open-closed hinge overlay ---
img_cryst <- readPNG(file.path(ASSET_DIR, "p71447_crystal_overlay.png"))
img_af3   <- readPNG(file.path(ASSET_DIR, "p71447_af3_overlay.png"))
g_cryst   <- rasterGrob(img_cryst, interpolate = TRUE)
g_af3     <- rasterGrob(img_af3, interpolate = TRUE)

m_q54 <- st_json$p71447_audit$key_exp_vs_pred_metrics$Gln54_Lys145_ca_A
m_d8  <- st_json$p71447_audit$key_exp_vs_pred_metrics$Asp8_Arg49_ca_A

p_a <- ggplot() +
  coord_cartesian(xlim = c(0, 10), ylim = c(0, 6.8), expand = FALSE, clip = "off") +
  annotation_custom(g_cryst, xmin = 0.05, xmax = 4.90, ymin = 1.05, ymax = 5.45) +
  annotation_custom(g_af3,   xmin = 5.10, xmax = 9.95, ymin = 1.05, ymax = 5.45) +
  annotate("segment", x = 5.0, xend = 5.0, y = 0.90, yend = 5.65, colour = "#E2E6EC", linewidth = 0.4) +
  annotate("text", x = 2.48, y = 5.75, label = "Crystal (2WFA / 2WF5)", family = "Helvetica", fontface = "bold", size = 2.45, colour = "#1F2328") +
  annotate("text", x = 7.52, y = 5.75, label = "Selected AF3 (seed 139 / 115)", family = "Helvetica", fontface = "bold", size = 2.45, colour = "#1F2328") +
  annotate(
    "text", x = 2.48, y = 0.56,
    label = sprintf(
      "Gln54\u2013Lys145: %.1f vs. %.1f \u00c5\nAsp8\u2013Arg49: %.1f vs. %.1f \u00c5",
      as.numeric(m_q54$exp_2WFA_open_altA), as.numeric(m_q54$exp_2WF5_closed_altA),
      as.numeric(m_d8$exp_2WFA_open_altA),  as.numeric(m_d8$exp_2WF5_closed_altA)
    ),
    family = "Helvetica", size = 2.02, colour = "#333840", lineheight = 1.15
  ) +
  annotate(
    "text", x = 7.52, y = 0.56,
    label = sprintf(
      "Gln54\u2013Lys145: %.1f vs. %.1f \u00c5\nAsp8\u2013Arg49: %.1f vs. %.1f \u00c5",
      as.numeric(m_q54$pred_example_open), as.numeric(m_q54$pred_example_closed),
      as.numeric(m_d8$pred_example_open),  as.numeric(m_d8$pred_example_closed)
    ),
    family = "Helvetica", size = 2.02, colour = "#333840", lineheight = 1.15
  ) +
  # Color key bar
  annotate("point", x = 0.45, y = 6.42, colour = PAL$sf, size = 2.0, shape = 15) +
  annotate("text",  x = 0.68, y = 6.42, label = "Open cap", hjust = 0, family = "Helvetica", size = 2.1, colour = "#22262C") +
  annotate("point", x = 2.75, y = 6.42, colour = PAL$lr_all5, size = 2.0, shape = 15) +
  annotate("text",  x = 2.98, y = 6.42, label = "Closed cap", hjust = 0, family = "Helvetica", size = 2.1, colour = "#22262C") +
  annotate("point", x = 5.25, y = 6.42, colour = "#C5CFD8", size = 2.0, shape = 15) +
  annotate("text",  x = 5.48, y = 6.42, label = "Aligned core", hjust = 0, family = "Helvetica", size = 2.1, colour = "#22262C") +
  annotate("point", x = 7.92, y = 6.42, colour = PAL$deepsets, size = 2.0, shape = 16) +
  annotate("text",  x = 8.15, y = 6.42, label = "Lys145 C\u03b1", hjust = 0, family = "Helvetica", size = 2.1, colour = "#22262C") +
  labs(title = expression(bold("P71447 (\u03b2-PGM) open\u2013closed hinge"))) +
  theme_void(base_family = "Helvetica") +
  theme(
    plot.title  = element_text(family = "Helvetica", size = 8.5, face = "bold", colour = "#111111", hjust = 0, margin = margin(l = 14, b = 3)),
    plot.margin = margin(5, 8, 4, 4)
  )

# --- Panel b: Real 5-candidate ensemble (P24182, Default mode, seed 148) ---
p2 <- cand_tbl %>%
  filter(uniprot_id == "P24182") %>%
  arrange(plddt_rank) %>%
  mutate(
    y_pos     = 6 - plddt_rank,
    state_key = ifelse(grepl("state1", matched_state), "State A (1BNC)", "State B (2V5A)"),
    role_tag  = case_when(
      is_r1 == 1  ~ "Keep (r\u2081)",
      is_far == 1 ~ "Most distant",
      is_r5 == 1  ~ "Rank 5 (r\u2085)",
      TRUE        ~ ""
    ),
    stroke_col = case_when(
      is_r1 == 1  ~ PAL$lr_all5,
      is_far == 1 ~ PAL$sf,
      is_r5 == 1  ~ PAL$s5,
      TRUE        ~ "#D4DBE3"
    ),
    fill_col = ifelse(grepl("state1", matched_state), "#FDF1EE", "#EEF3FA"),
    txt_col  = ifelse(grepl("state1", matched_state), PAL$sf, PAL$lr_all5),
    plddt_s  = sprintf("%.4f", pLDDT),
    dist_s   = sprintf("%.3f", D_from_r1_clip),
    rk_lbl   = paste0("italic(r)[", plddt_rank, "]")
  )

plddt_span <- max(p2$pLDDT) - min(p2$pLDDT)

p_b <- ggplot(p2) +
  coord_cartesian(xlim = c(0, 10), ylim = c(0.15, 6.25), expand = FALSE, clip = "off") +
  annotate("text", x = 0.55, y = 5.75, label = "Rank",            family = "Helvetica", fontface = "bold", size = 2.05, colour = "#555B65", hjust = 0.5) +
  annotate("text", x = 2.05, y = 5.75, label = "pLDDT",           family = "Helvetica", fontface = "bold", size = 2.05, colour = "#555B65", hjust = 0.5) +
  annotate("text", x = 3.70, y = 5.75, label = "Dist. to r\u2081",family = "Helvetica", fontface = "bold", size = 2.05, colour = "#555B65", hjust = 0.5) +
  annotate("text", x = 5.85, y = 5.75, label = "Post-hoc state*", family = "Helvetica", fontface = "bold", size = 2.05, colour = "#555B65", hjust = 0.5) +
  annotate("text", x = 8.55, y = 5.75, label = "Role",            family = "Helvetica", fontface = "bold", size = 2.05, colour = "#555B65", hjust = 0.5) +
  annotate("segment", x = 0.05, xend = 9.95, y = 5.52, yend = 5.52, colour = "#D4DBE3", linewidth = 0.4) +
  geom_rect(
    aes(xmin = 0.05, xmax = 9.95, ymin = y_pos - 0.38, ymax = y_pos + 0.38, fill = I(fill_col), colour = I(stroke_col)),
    linewidth = ifelse(p2$is_r1 == 1 | p2$is_far == 1 | p2$is_r5 == 1, 0.72, 0.35)
  ) +
  geom_text(aes(x = 0.55, y = y_pos, label = rk_lbl), parse = TRUE, family = "Helvetica", fontface = "bold", size = 2.3, colour = "#1F2328") +
  geom_text(aes(x = 2.05, y = y_pos, label = plddt_s), family = "Helvetica", size = 2.15, colour = "#1F2328") +
  geom_text(aes(x = 3.70, y = y_pos, label = dist_s),  family = "Helvetica", size = 2.15, colour = "#333840") +
  geom_text(aes(x = 5.85, y = y_pos, label = state_key, colour = I(txt_col)), family = "Helvetica", fontface = "bold", size = 2.08) +
  geom_text(aes(x = 8.55, y = y_pos, label = role_tag, colour = I(stroke_col)), family = "Helvetica", fontface = "bold", size = 2.02) +
  annotate(
    "text", x = 0.08, y = 0.34, hjust = 0,
    label = sprintf("pLDDT span = %.4f. *Post-hoc reference state (evaluation only).", plddt_span),
    family = "Helvetica", size = 1.88, colour = "#555B65"
  ) +
  labs(title = "Real ensemble (P24182, seed 148)") +
  theme_void(base_family = "Helvetica") +
  theme(
    plot.title  = element_text(family = "Helvetica", size = 8.5, face = "bold", colour = "#111111", hjust = 0, margin = margin(l = 14, b = 3)),
    plot.margin = margin(5, 6, 4, 10)
  )

# --- Panel c: Explicit denominator — Pool dual-state coverage (G = 1, protein-equal-weight) ---
df_pool <- rl_tbl %>%
  filter(strategy_group == "fixed_r1", strategy == "1+far") %>%
  mutate(
    mode_lbl = factor_mode(mode, reverse = TRUE),
    pct_G    = 100 * pool_coverage,
    lbl_G    = ifelse(
      mode == "vanilla",
      sprintf("%.2f%% (2,704 / 21,400)", pct_G),
      sprintf("%.2f%%", pct_G)
    )
  )

p_c <- ggplot(df_pool, aes(y = mode_lbl)) +
  geom_col(aes(x = 100), fill = "#ECEFF3", width = 0.56) +
  geom_col(aes(x = pct_G), fill = PAL$deepsets, width = 0.56, alpha = 0.90) +
  geom_text(
    aes(x = pct_G + 2.2, label = lbl_G),
    hjust = 0, family = "Helvetica", fontface = "bold", size = 2.12, colour = "#1F2328"
  ) +
  annotate("text", x = 98, y = 0.55, label = "G = 0 (unhit pool)", hjust = 1, family = "Helvetica", size = 1.85, colour = "#7A7F87") +
  scale_x_continuous(limits = c(0, 104), breaks = c(0, 25, 50, 75, 100), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(
    title = expression(bold("Pool dual-state groups (") * bolditalic(G) * bold(" = 1)")),
    subtitle = "Protein-equal-weight denominator \u2192 panel d",
    x = "All 5-candidate groups (%)",
    y = NULL
  ) +
  theme_nature() +
  theme(
    axis.text.y = element_text(face = "bold", colour = "#1F2328"),
    plot.margin = margin(5, 8, 4, 5)
  )

# --- Panel d: Conditional dual-state retention ladder (conditioned on G = 1, protein-equal-weight) ---
strat_lv   <- c("1+2", "1+3", "1+4", "1+5", "1+far")
strat_disp <- c("1+2", "1+3", "1+4", "1+5", "1+far")

df_d <- rl_tbl %>%
  filter(strategy_group == "fixed_r1", strategy %in% strat_lv) %>%
  mutate(
    mode_lbl = factor_mode(mode),
    strat_f  = factor(strategy, levels = strat_lv, labels = strat_disp),
    ret_pct  = 100 * cond_retention
  )

df_d_lbl <- df_d %>%
  filter(mode == "vanilla", strategy %in% c("1+2", "1+5", "1+far")) %>%
  mutate(
    callout = sprintf("%.1f%%", ret_pct),
    y_lbl   = ifelse(strategy == "1+2", 34.5, ret_pct + 6.8)
  )

p_d <- ggplot(df_d, aes(x = strat_f, y = ret_pct, group = mode_lbl, colour = mode_lbl, shape = mode_lbl)) +
  geom_col(
    data = df_d %>% filter(mode == "vanilla"),
    aes(x = strat_f, y = ret_pct),
    inherit.aes = FALSE,
    width = 0.48, fill = "#EDF2F7", colour = NA
  ) +
  geom_line(linewidth = 0.75) +
  geom_point(size = 2.15) +
  geom_text(
    data = df_d_lbl,
    aes(x = strat_f, y = y_lbl, label = callout),
    inherit.aes = FALSE,
    family = "Helvetica", fontface = "bold", size = 2.15, colour = "#2B3038"
  ) +
  scale_colour_manual(values = MODE_COLS) +
  scale_shape_manual(values = MODE_SHAPES) +
  scale_y_continuous(limits = c(0, 106), breaks = seq(0, 100, by = 25), labels = function(x) paste0(x, "%"), expand = c(0.01, 0)) +
  labs(
    title = expression(bold("Conditional dual-state retention (given ") * bolditalic(G) * bold(" = 1)")),
    subtitle = "Protein-equal-weight retention; bars show Default",
    x = "Retained pair (from 5 pLDDT-ranked conformers)",
    y = "Retention of dual-state groups (%)"
  ) +
  theme_nature() +
  theme(
    legend.position = "top",
    legend.justification = "left",
    legend.box.spacing = unit(2, "pt"),
    plot.margin = margin(5, 6, 4, 14)
  ) +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Assemble Fig 1 (190 x 138 mm)
top_row <- free(p_a, side = "l") + p_b + plot_layout(widths = c(1.12, 1.04))
bot_row <- p_c + p_d + plot_layout(widths = c(0.88, 1.28))
fig1 <- (top_row / bot_row) +
  plot_layout(heights = c(1.04, 1.02)) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme()

save_pub_figure(fig1, "fig01_motivation_and_ranking_ladder", width_mm = 190, height_mm = 138)
