# Shared publication visual system (Nature / NSMB style) for the 6-figure manuscript suite.
# Outputs strictly to results/budget_screening/figures_manuscript/ so earlier figures/ stay preserved.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(ggsci)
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
  if (dir.exists("results/budget_screening")) {
    return(normalizePath(".", mustWork = TRUE))
  }
  stop("Cannot locate conformation_screening root directory.")
}

CS_ROOT    <- resolve_cs_root()
R1_TBL_DIR <- file.path(CS_ROOT, "results", "tables")
TBL_DIR    <- file.path(CS_ROOT, "results", "budget_screening", "tables")
HOM_DIR    <- file.path(CS_ROOT, "results", "budget_screening", "homology")
FIG_DIR    <- file.path(CS_ROOT, "results", "budget_screening", "figures_manuscript")
ASSET_DIR  <- file.path(FIG_DIR, "assets")
dir.create(ASSET_DIR, recursive = TRUE, showWarnings = FALSE)

# Exact ggsci NPG palette (NRC)
NPG_RAW <- ggsci::pal_npg("nrc")(10)
names(NPG_RAW) <- c(
  "vermilion", "cyan", "teal", "navy", "salmon",
  "slate", "mint", "crimson", "brown", "sand"
)

# Unified semantic color registry shared across Fig 1 - Fig 6 and Fig S1
PAL <- list(
  sf        = NPG_RAW[["vermilion"]], # #E64B35 — Most-distant rule (S_f) / far / Open state
  s5        = NPG_RAW[["slate"]],     # #8491B4 — Rank-5 rule (S_5) / r_5 / Ranking effect
  lr_all5   = NPG_RAW[["navy"]],      # #3C5488 — LR (all-5) / Closed state
  deepsets  = NPG_RAW[["teal"]],      # #00A087 — Deep Sets
  lr_l1     = NPG_RAW[["cyan"]],      # #4DBBD5 — LR (+D_5) lightweight / Selection effect
  s5_far    = NPG_RAW[["salmon"]],    # #F39B7F — Secondary coral / Delta(50)
  lr_l3     = NPG_RAW[["brown"]],     # #7E6148 — LR (+10 pairs) / LR (pair)
  lr_l0     = NPG_RAW[["mint"]],      # #91D1C2 — LR (conf. only)
  crimson   = NPG_RAW[["crimson"]],   # #DC0000 — Warning / negative highlight
  sand      = NPG_RAW[["sand"]],      # #B09C85 — Muted neutral
  gray      = "#7A7F87",              # Random baseline / 0-pair rule
  muted_pt  = "#C5CCD6",              # Non-frontier workflows
  light_bg  = "#F6F8FA",              # Subtle panel tint
  zero_line = "#6E737B",              # Zero reference rule
  axis_col  = "#1F2328"               # Crisp dark charcoal
)

MODE_ORDER <- c("vanilla", "afsample2", "msa_subsampling", "clustering")
MODE_LABELS <- c(
  vanilla         = "Default",
  afsample2       = "MSA masking",
  msa_subsampling = "MSA subsampling",
  clustering      = "MSA clustering"
)
MODE_COLS <- c(
  "Default"         = PAL$s5,
  "MSA masking"     = PAL$lr_l1,
  "MSA subsampling" = PAL$deepsets,
  "MSA clustering"  = PAL$lr_all5
)
MODE_SHAPES <- c(
  "Default"         = 16,
  "MSA masking"     = 17,
  "MSA subsampling" = 15,
  "MSA clustering"  = 18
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

fmt_signed <- function(x, digits = 2) {
  sapply(x, function(v) {
    if (is.na(v)) return("")
    if (abs(v) < 0.5 * 10^(-digits)) return(sprintf(paste0("%.", digits, "f"), 0))
    if (v > 0) return(sprintf(paste0("+%.", digits, "f"), v))
    sprintf(paste0("\u2212%.", digits, "f"), abs(v))
  }, USE.NAMES = FALSE)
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

theme_nature <- function(base_size = 7.5, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      text              = element_text(family = base_family, colour = PAL$axis_col),
      plot.title        = element_text(size = base_size + 1.0, face = "bold", colour = "#111111", hjust = 0, margin = margin(b = 4)),
      plot.subtitle     = element_text(size = base_size - 0.4, colour = "#555B65", hjust = 0, margin = margin(b = 4)),
      axis.title        = element_text(size = base_size + 0.3, colour = PAL$axis_col, face = "plain"),
      axis.title.x      = element_text(margin = margin(t = 4)),
      axis.title.y      = element_text(margin = margin(r = 4)),
      axis.text         = element_text(size = base_size - 0.3, colour = "#333840"),
      axis.line         = element_line(colour = PAL$axis_col, linewidth = 0.42),
      axis.ticks        = element_line(colour = PAL$axis_col, linewidth = 0.35),
      axis.ticks.length = unit(2.2, "pt"),
      panel.background  = element_rect(fill = "white", colour = NA),
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.grid.major  = element_blank(),
      panel.grid.minor  = element_blank(),
      strip.background  = element_blank(),
      strip.text        = element_text(size = base_size + 0.2, face = "bold", colour = "#111111", margin = margin(b = 4)),
      legend.background = element_blank(),
      legend.key        = element_blank(),
      legend.title      = element_blank(),
      legend.text       = element_text(size = base_size - 0.3, colour = "#22262C"),
      legend.key.height = unit(8.5, "pt"),
      legend.key.width  = unit(14, "pt"),
      legend.margin     = margin(0, 0, 0, 0),
      legend.box.margin = margin(0, 0, 0, 0),
      plot.margin       = margin(5, 6, 4, 5)
    )
}

patchwork_nature_theme <- function() {
  theme(
    plot.tag = element_text(family = "Helvetica", face = "bold", size = 10, colour = "#000000"),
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
