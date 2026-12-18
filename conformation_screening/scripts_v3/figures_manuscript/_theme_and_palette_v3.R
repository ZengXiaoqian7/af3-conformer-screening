# Authentic structural-bioinformatics publication visual system (v3.2).
# Inspired by Lidbrink et al. 2026 Comm. Chem., Del Alamo et al. 2022 eLife,
# Cfold 2024 Nat. Comm., and AFsample2 2025 Comm. Bio.:
#   - Restrained, low-saturation colorblind-safe palette (seaborn muted / Okabe-Ito inspired)
#   - Closed 4-sided fine panel frame (#333333) + ultra-subtle major gridlines (#ECEFF2)
#   - Centered plain-weight short panel titles (no heavy bold left-aligned dashboard headers)
#   - In-panel translucent corner legends or single shared legends
#   - Outlined scatter points (shape = 21..24 with crisp charcoal stroke)
#   - Outputs PDF + SVG + 450 DPI PNG into results/refactored_v3/figures_manuscript/

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(ggrepel)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(jsonlite)
  library(scales)
  library(ragg)
  library(svglite)
})

resolve_cs_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE)
    return(normalizePath(file.path(dirname(script_path), "..", ".."), mustWork = TRUE))
  }
  if (dir.exists("results/refactored_v3")) {
    return(normalizePath(".", mustWork = TRUE))
  }
  stop("Cannot locate conformation_screening root directory.")
}

CS_ROOT    <- resolve_cs_root()
R1_TBL_DIR <- file.path(CS_ROOT, "results", "tables")
BS_TBL_DIR <- file.path(CS_ROOT, "results", "budget_screening", "tables")
V3_TBL_DIR <- file.path(CS_ROOT, "results", "refactored_v3", "tables")
FIG_DIR    <- file.path(CS_ROOT, "results", "refactored_v3", "figures_manuscript")
ASSET_DIR  <- file.path(FIG_DIR, "assets")
dir.create(ASSET_DIR, recursive = TRUE, showWarnings = FALSE)

# Restrained, low-saturation scientific print palette (seaborn muted / Okabe-Ito inspired)
PAL <- list(
  steel     = "#2B5C8F",  # Deep steel blue — Closed / Default / LR (all-5)
  brick     = "#C44E52",  # Muted brick red — Open / 1+far / nonlinear gate / alert
  ochre     = "#CC7832",  # Burnt ochre — Warm accent / anti-aligned / Tier(0.70)
  sage      = "#4C9A73",  # Muted sage green — Deep Sets / FloorPower / MSA subsampling
  plum      = "#7A5C99",  # Muted plum purple — MSA clustering
  sky       = "#5A9CB8",  # Muted dusty blue — MSA masking / Tier(0.50)
  umber     = "#8C6D46",  # Warm umber brown — HGBDT / moderate
  slate     = "#6E859E",  # Soft slate blue — 1+5 / r5
  sand      = "#B5A287",  # Warm sand — Near-neutral
  gray      = "#7F858D",  # Neutral gray — Random baseline
  light_pt  = "#B8C0C8",  # Translucent background dots
  light_bar = "#D7DCE2",  # Secondary soft bar fill
  pale_bar  = "#EEF0F3",  # Faint neutral bar fill
  grid_col  = "#ECEFF2",  # Ultra-subtle major gridline
  frame_col = "#333333",  # Crisp 4-sided panel border
  zero_line = "#6A7078",  # Reference line
  ink       = "#1F2328"   # Primary typography charcoal
)

MODE_ORDER <- c("vanilla", "afsample2", "msa_subsampling", "clustering")
MODE_LABELS <- c(
  vanilla         = "Default",
  afsample2       = "MSA masking",
  msa_subsampling = "MSA subsampling",
  clustering      = "MSA clustering"
)
MODE_COLS <- c(
  "Default"         = PAL$steel,
  "MSA masking"     = PAL$sky,
  "MSA subsampling" = PAL$sage,
  "MSA clustering"  = PAL$plum
)
MODE_SHAPES <- c(
  "Default"         = 21,
  "MSA masking"     = 24,
  "MSA subsampling" = 22,
  "MSA clustering"  = 23
)

factor_mode <- function(x, reverse = FALSE) {
  lv <- unname(MODE_LABELS[MODE_ORDER])
  if (reverse) lv <- rev(lv)
  factor(MODE_LABELS[as.character(x)], levels = lv)
}

fmt_minus <- function(x, digits = NULL) {
  out <- if (is.null(digits)) {
    format(x, trim = TRUE, scientific = FALSE)
  } else {
    sprintf(paste0("%.", digits, "f"), x)
  }
  out <- gsub("^-0(\\.0+)?$", "0\\1", out)
  gsub("-", "\u2212", out)
}

label_minus <- function(accuracy = NULL) {
  function(x) {
    s <- if (is.null(accuracy)) {
      scales::label_number(drop0trailing = TRUE)(x)
    } else {
      scales::label_number(accuracy = accuracy)(x)
    }
    gsub("-", "\u2212", s)
  }
}

# Authentic structural-bioinformatics journal theme: 4-sided fine frame + subtle major grid + plain centered title
theme_structbio <- function(base_size = 7.4, base_family = "Helvetica") {
  theme_bw(base_size = base_size, base_family = base_family) +
    theme(
      text              = element_text(family = base_family, colour = PAL$ink),
      plot.title        = element_text(size = base_size + 0.5, face = "plain", colour = "#1F2328", hjust = 0.5, margin = margin(b = 3.5)),
      plot.subtitle     = element_blank(),
      axis.title        = element_text(size = base_size + 0.1, colour = PAL$ink, face = "plain"),
      axis.title.x      = element_text(margin = margin(t = 3.5)),
      axis.title.y      = element_text(margin = margin(r = 3.5)),
      axis.text         = element_text(size = base_size - 0.3, colour = "#333840"),
      axis.line         = element_blank(),
      axis.ticks        = element_line(colour = PAL$frame_col, linewidth = 0.34),
      axis.ticks.length = unit(2.0, "pt"),
      panel.border      = element_rect(colour = PAL$frame_col, fill = NA, linewidth = 0.45),
      panel.background  = element_rect(fill = "white", colour = NA),
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.grid.major  = element_line(colour = PAL$grid_col, linewidth = 0.25),
      panel.grid.minor  = element_blank(),
      strip.background  = element_blank(),
      strip.text        = element_text(size = base_size + 0.1, face = "plain", colour = "#1F2328", margin = margin(b = 3)),
      legend.background = element_rect(fill = scales::alpha("white", 0.88), colour = "#D4D9E0", linewidth = 0.25),
      legend.key        = element_blank(),
      legend.title      = element_blank(),
      legend.text       = element_text(size = base_size - 0.6, colour = "#22262C"),
      legend.key.height = unit(7.5, "pt"),
      legend.key.width  = unit(11.5, "pt"),
      legend.margin     = margin(2.5, 4, 2.5, 4),
      legend.box.margin = margin(0, 0, 0, 0),
      plot.margin       = margin(4.5, 5.5, 4, 4.5)
    )
}

# Clean unboxed legend helper for shared bottom legends
legend_shared_clean <- function() {
  theme(
    legend.position   = "bottom",
    legend.background = element_blank(),
    legend.margin     = margin(1, 2, 1, 2)
  )
}

patchwork_journal_theme <- function() {
  theme(
    plot.tag          = element_text(family = "Helvetica", face = "bold", size = 9.5, colour = "#000000"),
    plot.tag.position = c(0.0, 1.0)
  )
}

save_pub_figure <- function(plot_obj, stem, width_mm, height_mm) {
  w_in <- width_mm / 25.4
  h_in <- height_mm / 25.4

  pdf_path <- file.path(FIG_DIR, paste0(stem, ".pdf"))
  svg_path <- file.path(FIG_DIR, paste0(stem, ".svg"))
  png_path <- file.path(FIG_DIR, paste0(stem, ".png"))

  grDevices::cairo_pdf(filename = pdf_path, width = w_in, height = h_in, family = "Helvetica")
  print(plot_obj)
  grDevices::dev.off()

  svglite::svglite(filename = svg_path, width = w_in, height = h_in, system_fonts = list(sans = "Helvetica"))
  print(plot_obj)
  grDevices::dev.off()

  ragg::agg_png(filename = png_path, width = width_mm, height = height_mm, units = "mm", res = 450, background = "white")
  print(plot_obj)
  grDevices::dev.off()

  cat(sprintf("Saved %s (.pdf, .svg, 450-DPI .png | %.0fx%.0f mm)\n", stem, width_mm, height_mm))
}
