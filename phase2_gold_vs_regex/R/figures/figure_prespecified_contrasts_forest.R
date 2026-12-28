# Figure (3.2.6): Prespecified differences in pooled F1 between Phase 2 model
# conditions, with 95% bootstrap confidence intervals (forest plot).
# Input:  output/model_comparison_results.xlsx, sheet "bootstrap_comparisons"
# Output: output/Visualizations/figure_prespecified_contrasts_forest.png

library(readxl)
library(dplyr)
library(ggplot2)

boot <- read_excel("output/model_comparison_results.xlsx", sheet = "bootstrap_comparisons")

# Map the sheet's raw comparison labels to the shortened figure labels,
# keeping the Interaction row last (bottom of the plot)
label_map <- c(
  "BERT×Gold - CNN×Gold"   = "BiomedBERT − CNN (Gold)",
  "BERT×Regex - CNN×Regex" = "BiomedBERT − CNN (Regex)",
  "CNN×Gold - CNN×Regex"   = "Gold − Regex (CNN)",
  "BERT×Gold - BERT×Regex" = "Gold − Regex (BiomedBERT)",
  "Interaction"                       = "Interaction"
)
contrast_order <- c("BiomedBERT − CNN (Gold)", "BiomedBERT − CNN (Regex)",
                     "Gold − Regex (CNN)", "Gold − Regex (BiomedBERT)", "Interaction")

unmapped <- setdiff(boot$comparison, names(label_map))
if (length(unmapped) > 0) {
  stop("Unrecognized comparison label(s) in bootstrap_comparisons sheet: ",
       paste(unmapped, collapse = ", "), " -- update label_map.")
}

plot_df <- boot %>%
  mutate(contrast = recode(comparison, !!!label_map)) %>%
  select(contrast, estimate = point_estimate, lower = ci_low, upper = ci_high) %>%
  mutate(contrast = factor(contrast, levels = rev(contrast_order)))

print(plot_df)

p <- ggplot(plot_df, aes(x = estimate, y = contrast)) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.7, color = "#898781") +
  geom_errorbarh(aes(xmin = lower, xmax = upper), height = 0.15, linewidth = 0.8, color = "#2a78d6") +
  geom_point(size = 3, color = "#2a78d6") +
  scale_x_continuous(limits = c(-0.05, 0.03), breaks = seq(-0.05, 0.03, 0.01)) +
  labs(x = "Difference in pooled F1", y = NULL) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#0b0b0b", size = 11),
    axis.title.x = element_text(face = "bold", color = "#0b0b0b", margin = margin(t = 8))
  )

print(p)

dir.create("output/Visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/Visualizations/figure_prespecified_contrasts_forest.png",
  plot = p, width = 7, height = 4.5, dpi = 300, bg = "#fcfcfb"
)
