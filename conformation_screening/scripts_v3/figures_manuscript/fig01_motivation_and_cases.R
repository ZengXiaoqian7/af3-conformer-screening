#!/usr/bin/env Rscript
# Figure 1 (v3.2): Structural motivation, 2D conformational landscapes (1,000 models each), and P71447 active-site geometry.
#   - Panel a: Native PyMOL rigid-core overlays of P71447 crystal (2WFA/2WF5) vs selected AF3 (seed 139/115).
#   - Panel b: Side-by-side 2D TM(state 1) vs TM(state 2) conformational landscapes for P71447 (1,000 models,
#       seed 139 highlighted: r1..r4 closed, r5=far open) and P24182 (1,000 models, seed 148 highlighted:
#       r1/r4/r5 state B, r2=far state A), with y=x diagonal and tau_p thresholds.
#   - Panel c: Compact open-minus-closed hinge distance & single-residue SASA comparison (crystal vs AF3 median).

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette_v3.R"))
suppressPackageStartupMessages({
  library(png)
  library(grid)
})

land_tbl <- read_csv(file.path(V3_TBL_DIR, "v3_01_exemplar_landscapes.csv"), show_col_types = FALSE)
p7_tbl   <- read_csv(file.path(R1_TBL_DIR, "14_p71447_exp_vs_pred_comparison.csv"), show_col_types = FALSE)

# --- Panel a: P71447 PyMOL crystal vs selected AF3 3D overlay ---
img_cryst <- readPNG(file.path(ASSET_DIR, "p71447_crystal_overlay.png"))
img_af3   <- readPNG(file.path(ASSET_DIR, "p71447_af3_overlay.png"))
g_cryst   <- rasterGrob(img_cryst, interpolate = TRUE)
g_af3     <- rasterGrob(img_af3, interpolate = TRUE)

p_a <- ggplot() +
  coord_cartesian(xlim = c(0, 10), ylim = c(0.45, 6.75), expand = FALSE, clip = "off") +
  annotation_custom(g_cryst, xmin = 0.05, xmax = 4.88, ymin = 0.85, ymax = 5.55) +
  annotation_custom(g_af3,   xmin = 5.12, xmax = 9.95, ymin = 0.85, ymax = 5.55) +
  annotate("segment", x = 5.0, xend = 5.0, y = 0.90, yend = 5.75, colour = "#DCE1E8", linewidth = 0.38) +
  annotate("text", x = 2.46, y = 5.88, label = "Crystal (2WFA / 2WF5)", family = "Helvetica", size = 2.35, colour = PAL$ink) +
  annotate("text", x = 7.54, y = 5.88, label = "Selected AF3 (seed 139 / 115)", family = "Helvetica", size = 2.35, colour = PAL$ink) +
  annotate("point", x = 0.55, y = 6.46, fill = "#E64B35", colour = "#333333", size = 1.9, shape = 22, stroke = 0.3) +
  annotate("text",  x = 0.82, y = 6.46, label = "Open cap", hjust = 0, family = "Helvetica", size = 2.02, colour = "#22262C") +
  annotate("point", x = 2.90, y = 6.46, fill = "#3C5488", colour = "#333333", size = 1.9, shape = 22, stroke = 0.3) +
  annotate("text",  x = 3.17, y = 6.46, label = "Closed cap", hjust = 0, family = "Helvetica", size = 2.02, colour = "#22262C") +
  annotate("point", x = 5.45, y = 6.46, fill = "#CBD4DD", colour = "#555B65", size = 1.9, shape = 22, stroke = 0.3) +
  annotate("text",  x = 5.72, y = 6.46, label = "Core", hjust = 0, family = "Helvetica", size = 2.02, colour = "#22262C") +
  annotate("point", x = 7.35, y = 6.46, fill = "#00A087", colour = "#333333", size = 1.9, shape = 21, stroke = 0.3) +
  annotate("text",  x = 7.62, y = 6.46, label = "Lys145 C\u03b1", hjust = 0, family = "Helvetica", size = 2.02, colour = "#22262C") +
  labs(title = expression("P71447 (\u03b2-PGM) open\u2013closed hinge")) +
  theme_void(base_family = "Helvetica") +
  theme(
    plot.title  = element_text(family = "Helvetica", size = 7.9, face = "plain", colour = PAL$ink, hjust = 0.5, margin = margin(b = 2)),
    plot.margin = margin(4, 4, 2, 4)
  )

# --- Panel b: Side-by-side 2D TM(state 1) vs TM(state 2) conformational landscapes (1,000 models each) ---
make_landscape <- function(uid, panel_title, xlab_txt, ylab_txt, lims, brks, show_leg = FALSE) {
  df_all <- land_tbl %>% filter(uniprot_id == uid)
  tau_v  <- unique(df_all$tau_p)[1]
  df_bg  <- df_all %>% filter(is_highlight_seed == 0)
  df_hi  <- df_all %>%
    filter(is_highlight_seed == 1) %>%
    arrange(plddt_rank) %>%
    mutate(
      role = case_when(
        is_r1 == 1               ~ "r1",
        is_r5 == 1 & is_far == 1 ~ "r5 (far)",
        is_far == 1              ~ "far",
        is_r5 == 1               ~ "r5",
        TRUE                     ~ "r2\u2013r4"
      ),
      role_f = factor(role, levels = c("r1", "far", "r5 (far)", "r5", "r2\u2013r4")),
      pt_lbl = case_when(
        is_r1 == 1               ~ "r1",
        is_r5 == 1 & is_far == 1 ~ "r5 (far)",
        is_far == 1              ~ paste0("r", plddt_rank, " (far)"),
        is_r5 == 1               ~ "r5",
        TRUE                     ~ ""
      )
    )

  role_fills <- c(
    "r1"        = PAL$steel,
    "r5 (far)"  = PAL$brick,
    "far"       = PAL$brick,
    "r5"        = PAL$ochre,
    "r2\u2013r4" = "#DCE2E8"
  )

  # Separate clean callout points (only r1, far/r5)
  df_lbl <- df_hi %>% filter(pt_lbl != "")
  if (uid == "P71447") {
    df_lbl <- df_lbl %>%
      mutate(
        nx = ifelse(is_r1 == 1, 0.030, -0.042),
        ny = ifelse(is_r1 == 1, -0.025, 0.030)
      )
  } else {
    df_lbl <- df_lbl %>%
      mutate(
        nx = case_when(is_r1 == 1 ~ 0.024, is_far == 1 ~ -0.030, TRUE ~ 0.024),
        ny = case_when(is_r1 == 1 ~ -0.014, is_far == 1 ~ 0.026, TRUE ~ -0.026)
      )
  }

  p <- ggplot() +
    geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = "#8C939C", linewidth = 0.35) +
    geom_vline(xintercept = tau_v, linetype = "dashed", colour = "#8C939C", linewidth = 0.32) +
    geom_hline(yintercept = tau_v, linetype = "dashed", colour = "#8C939C", linewidth = 0.32) +
    geom_point(data = df_bg, aes(x = tm_ref1, y = tm_ref2), colour = "#A7B0BA", alpha = 0.32, size = 1.0, shape = 16) +
    geom_point(
      data = df_hi %>% filter(role == "r2\u2013r4"),
      aes(x = tm_ref1, y = tm_ref2, fill = role_f),
      shape = 21, colour = "#22262C", size = 2.4, stroke = 0.40
    ) +
    geom_point(
      data = df_hi %>% filter(role != "r2\u2013r4"),
      aes(x = tm_ref1, y = tm_ref2, fill = role_f),
      shape = 21, colour = "#111111", size = 2.85, stroke = 0.50
    ) +
    geom_text_repel(
      data = df_lbl,
      aes(x = tm_ref1, y = tm_ref2, label = pt_lbl),
      nudge_x = df_lbl$nx, nudge_y = df_lbl$ny,
      family = "Helvetica", fontface = "bold", size = 2.05, colour = PAL$ink,
      box.padding = 0.18, point.padding = 0.18, min.segment.length = 0.02,
      segment.size = 0.30, segment.colour = "#555B65", seed = 2026
    ) +
    scale_fill_manual(values = role_fills, guide = "none") +
    coord_fixed(xlim = lims, ylim = lims, expand = FALSE) +
    scale_x_continuous(breaks = brks) +
    scale_y_continuous(breaks = brks) +
    labs(title = panel_title, x = xlab_txt, y = ylab_txt) +
    theme_structbio() +
    theme(plot.margin = margin(4, 5, 3, 5))

  p
}

p_b1 <- make_landscape(
  "P71447",
  "P71447 (seed 139, aligned)",
  "TM-score to open (2WFA)",
  "TM-score to closed (2WF5)",
  lims = c(0.795, 1.005), brks = c(0.80, 0.85, 0.90, 0.95, 1.00)
)

p_b2 <- make_landscape(
  "P24182",
  "P24182 (seed 148, anti-aligned)",
  "TM-score to state A (1BNC)",
  "TM-score to state B (2V5A)",
  lims = c(0.885, 1.005), brks = c(0.90, 0.94, 0.98)
)

# --- Panel c: Compact P71447 active-site geometry (zero bar-top number stickers) ---
c_dist <- p7_tbl %>%
  filter(metric %in% c("Gln54_Lys145_ca_A", "Asp8_Arg49_ca_A", "cap_core_centroid_dist_A")) %>%
  mutate(
    lbl = factor(
      c(Gln54_Lys145_ca_A        = "Gln54\u2013Lys145",
        Asp8_Arg49_ca_A          = "Asp8\u2013Arg49",
        cap_core_centroid_dist_A = "Cap\u2013core")[metric],
      levels = c("Gln54\u2013Lys145", "Asp8\u2013Arg49", "Cap\u2013core")
    )
  ) %>%
  select(lbl, Crystal = exp_diff_open_minus_closed_altA, `AF3 median` = pred_sel_median_diff) %>%
  pivot_longer(-lbl, names_to = "src", values_to = "val") %>%
  mutate(src = factor(src, levels = c("Crystal", "AF3 median")))

c_sasa <- p7_tbl %>%
  filter(metric %in% c("SASA_Lys145_d3", "SASA_Ser116_d3", "SASA_Asp8_d3")) %>%
  mutate(
    lbl = factor(
      c(SASA_Lys145_d3 = "Lys145", SASA_Ser116_d3 = "Ser116", SASA_Asp8_d3 = "Asp8")[metric],
      levels = c("Lys145", "Ser116", "Asp8")
    )
  ) %>%
  select(lbl, Crystal = exp_diff_open_minus_closed_altA, `AF3 median` = pred_sel_median_diff) %>%
  pivot_longer(-lbl, names_to = "src", values_to = "val") %>%
  mutate(src = factor(src, levels = c("Crystal", "AF3 median")))

src_cols <- c("Crystal" = PAL$steel, "AF3 median" = PAL$brick)

p_c1 <- ggplot(c_dist, aes(x = lbl, y = val, fill = src)) +
  geom_col(position = position_dodge(width = 0.64), width = 0.56, colour = "#22262C", linewidth = 0.25, alpha = 0.90) +
  scale_fill_manual(values = src_cols) +
  scale_y_continuous(limits = c(0, 9.5), breaks = seq(0, 8, by = 2), expand = c(0, 0)) +
  labs(title = "Hinge C\u03b1 distances", x = NULL, y = "\u0394 Distance (\u00c5)") +
  theme_structbio() +
  theme(
    legend.position      = c(0.97, 0.95),
    legend.justification = c(1, 1),
    plot.margin          = margin(4, 6, 4, 5)
  )

p_c2 <- ggplot(c_sasa, aes(x = lbl, y = val, fill = src)) +
  geom_col(position = position_dodge(width = 0.64), width = 0.56, colour = "#22262C", linewidth = 0.25, alpha = 0.90) +
  scale_fill_manual(values = src_cols, guide = "none") +
  scale_y_continuous(limits = c(0, 48), breaks = seq(0, 45, by = 15), expand = c(0, 0)) +
  labs(title = "Active-site SASA", x = NULL, y = "\u0394 SASA (\u00c5\u00b2)") +
  theme_structbio() +
  theme(plot.margin = margin(4, 5, 4, 8))

# Asymmetric 2-row composition (188 x 122 mm): Hero 3D + 2D landscapes on top, compact geometry below
top_b   <- p_b1 + p_b2 + plot_layout(widths = c(1, 1))
top_row <- free(p_a, side = "l") + wrap_elements(full = top_b) + plot_layout(widths = c(0.95, 1.25))
bot_row <- p_c1 + p_c2 + plot_layout(widths = c(1, 1))

fig1 <- (top_row / bot_row) +
  plot_layout(heights = c(1.24, 0.80)) +
  plot_annotation(tag_levels = list(c("a", "b", "c", ""))) &
  patchwork_journal_theme()

save_pub_figure(fig1, "fig01_motivation_and_cases", width_mm = 188, height_mm = 116)
