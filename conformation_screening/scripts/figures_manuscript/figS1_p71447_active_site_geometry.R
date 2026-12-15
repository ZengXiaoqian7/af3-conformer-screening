#!/usr/bin/env Rscript
# Supplementary Figure S1: Full active-site quantitative geometry validation of P71447 (beta-PGM).
# Companion to Fig 1a; compares crystal (2WFA - 2WF5) vs. selected AF3 predictions (n = 10/state)
# across C-alpha distances, active-site SASA, domain occlusion, and Asp8 local overshoot.

source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "_theme_and_palette.R"))

st_json <- fromJSON(file.path(TBL_DIR, "structural_case_and_zip_audit.json"))
p7_list <- st_json$p71447_audit$key_exp_vs_pred_metrics

extract_p7 <- function(key, lbl, grp) {
  x <- p7_list[[key]]
  tibble(
    metric_lbl = lbl,
    unit_grp   = grp,
    Crystal    = as.numeric(x$exp_diff_open_minus_closed_altA),
    AF3_median = as.numeric(x$pred_sel_median_diff)
  )
}

df_ca <- bind_rows(
  extract_p7("Gln54_Lys145_ca_A", "Gln54\u2013Lys145", "C\u03b1 distance \u0394 (\u00c5)"),
  extract_p7("Asp8_Arg49_ca_A",   "Asp8\u2013Arg49",   "C\u03b1 distance \u0394 (\u00c5)")
) %>%
  mutate(metric_lbl = factor(metric_lbl, levels = c("Asp8\u2013Arg49", "Gln54\u2013Lys145")))

df_sasa <- bind_rows(
  extract_p7("SASA7_d3",                 "7-residue SASA", "SASA / occlusion \u0394 (\u00c5\u00b2)"),
  extract_p7("domain_occlusion_sum7_d3", "Domain occlusion", "SASA / occlusion \u0394 (\u00c5\u00b2)"),
  extract_p7("SASA_Lys145_d3",           "Lys145 SASA",      "SASA / occlusion \u0394 (\u00c5\u00b2)"),
  extract_p7("SASA_Asp8_d3",             "Asp8 SASA",        "SASA / occlusion \u0394 (\u00c5\u00b2)")
) %>%
  mutate(metric_lbl = factor(metric_lbl, levels = rev(c("7-residue SASA", "Domain occlusion", "Lys145 SASA", "Asp8 SASA"))))

mk_panel <- function(df_wide, title_txt, x_lbl, x_lims = NULL, callout_asp8 = FALSE) {
  df_long <- df_wide %>%
    pivot_longer(cols = c(Crystal, AF3_median), names_to = "src", values_to = "val") %>%
    mutate(
      src = factor(
        ifelse(src == "Crystal", "Crystal (2WFA \u2212 2WF5)", "Selected AF3 median (n = 10/state)"),
        levels = c("Crystal (2WFA \u2212 2WF5)", "Selected AF3 median (n = 10/state)")
      )
    )
  p <- ggplot() +
    geom_vline(xintercept = 0, colour = PAL$zero_line, linewidth = 0.40, linetype = "dashed") +
    geom_segment(
      data = df_wide,
      aes(x = Crystal, xend = AF3_median, y = metric_lbl, yend = metric_lbl),
      colour = "#ADB5C0", linewidth = 0.78
    ) +
    geom_point(
      data = df_long,
      aes(x = val, y = metric_lbl, colour = src, shape = src),
      size = 2.4
    ) +
    scale_colour_manual(values = c(
      "Crystal (2WFA \u2212 2WF5)"         = PAL$sf,
      "Selected AF3 median (n = 10/state)" = PAL$lr_all5
    )) +
    scale_shape_manual(values = c(
      "Crystal (2WFA \u2212 2WF5)"         = 18,
      "Selected AF3 median (n = 10/state)" = 16
    )) +
    scale_x_continuous(labels = label_minus(), expand = expansion(mult = c(0.10, 0.14))) +
    labs(title = title_txt, x = x_lbl, y = NULL) +
    theme_nature() +
    theme(
      axis.text.y = element_text(face = "bold", colour = "#1F2328")
    )

  if (!is.null(x_lims)) {
    p <- p + coord_cartesian(xlim = x_lims)
  }
  if (callout_asp8) {
    a8 <- df_wide %>% filter(metric_lbl == "Asp8 SASA")
    p <- p +
      annotate(
        "text", x = a8$AF3_median + 12, y = 1,
        label = sprintf("Crystal %s vs. AF3 %s \u00c5\u00b2", fmt_signed(a8$Crystal, 2), fmt_signed(a8$AF3_median, 2)),
        hjust = 0, family = "Helvetica", size = 2.05, fontface = "bold", colour = PAL$lr_all5
      )
  }
  p
}

p_ca   <- mk_panel(df_ca,   "C\u03b1 hinge distances", "Distance difference (\u00c5)", x_lims = c(-0.5, 9.4)) + theme(plot.margin = margin(5, 16, 4, 5))
p_sasa <- mk_panel(df_sasa, "Active-site SASA and occlusion", "Area difference (\u00c5\u00b2)", x_lims = c(-145, 205), callout_asp8 = TRUE) + theme(plot.margin = margin(5, 6, 4, 14))

fig_s1 <- (p_ca + p_sasa + plot_layout(widths = c(0.82, 1.28), guides = "collect")) +
  plot_annotation(tag_levels = "a") &
  patchwork_nature_theme() &
  theme(legend.position = "top", legend.justification = "left")

save_pub_figure(fig_s1, "figS1_p71447_active_site_geometry", width_mm = 180, height_mm = 82)
