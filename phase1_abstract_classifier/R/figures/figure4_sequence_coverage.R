# Figure 4: Training/validation abstract coverage across candidate maximum
# sequence lengths in Phase 1 (manual vs. automatically labelled PMC corpus)
# Input:  output/model_Fever_MainText_manual/coverage_table_trainval.csv (n = 809)
#         output/model_Fever_MainText_pmc/coverage_table_trainval.csv    (n = 1274)
# Output: output/visualizations/figure4_sequence_coverage.png

library(ggplot2)
library(dplyr)

# Load Phase 1 coverage outputs (train/validation partition only)
manual_cov <- read.csv("output/model_Fever_MainText_manual/coverage_table_trainval.csv") %>%
  mutate(Corpus = "Manually labelled")
pmc_cov <- read.csv("output/model_Fever_MainText_pmc/coverage_table_trainval.csv") %>%
  mutate(Corpus = "Automatically labelled (PMC)")

# Combine into one long table, fixed factor order controls color/legend order
coverage <- bind_rows(pmc_cov, manual_cov) %>%
  mutate(Corpus = factor(Corpus, levels = c("Automatically labelled (PMC)", "Manually labelled")))

# Two-hue categorical palette (blue / orange), validated for colorblind-safe
# adjacent contrast; matched with distinct point shapes as a second cue
series_colors <- c("Automatically labelled (PMC)" = "#2a78d6",
                    "Manually labelled" = "#eb6834")
series_shapes <- c("Automatically labelled (PMC)" = 16,
                    "Manually labelled" = 17)

# Line chart: coverage (%) vs. candidate maximum sequence length, one line per corpus
p <- ggplot(
  coverage,
  aes(x = Padding_Length, y = Coverage_Percent, color = Corpus, shape = Corpus)
) +
  geom_line(linewidth = 1.1, lineend = "round") +
  geom_point(size = 3.2, stroke = 0) +
  # Adopted maximum sequence length, labelled in the empty space below the curves
  geom_vline(xintercept = 400, linetype = "dashed", linewidth = 0.6, color = "#898781") +
  annotate("text", x = 395, y = 12, label = "Selected length = 400 tokens",
           hjust = 1, color = "#52514e", size = 3.6) +
  scale_color_manual(values = series_colors) +
  scale_shape_manual(values = series_shapes) +
  scale_x_continuous(breaks = seq(150, 450, by = 50)) +
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, by = 20),
    labels = function(x) paste0(x, "%"),
    expand = expansion(mult = c(0, 0.04))
  ) +
  labs(x = "Maximum sequence length (tokens)", y = "Abstracts fully covered (%)") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#898781"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    axis.title.x = element_text(margin = margin(t = 8)),
    axis.title.y = element_text(margin = margin(r = 8)),
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(color = "#0b0b0b"),
    legend.key = element_blank()
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure4_sequence_coverage.png",
  plot = p,
  width = 7,
  height = 5,
  dpi = 300,
  bg = "#fcfcfb"
)
