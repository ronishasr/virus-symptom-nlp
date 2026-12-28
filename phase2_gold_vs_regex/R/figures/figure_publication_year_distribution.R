# Figure (3.2.1): Papers per publication year, filled by Gold label,
# all 600 Phase 2 papers
# Input:  data/CoV_Fever_GoldenLabels.csv
# Output: output/Visualizations/figure_publication_year_distribution.png

library(readr)
library(dplyr)
library(ggplot2)

df <- read_csv("data/CoV_Fever_GoldenLabels.csv")

plot_df <- df %>%
  transmute(
    year = as.integer(year),
    gold_label = as.integer(Fever_MainText_Gold)
  ) %>%
  mutate(
    gold_label = factor(gold_label, levels = c(0, 1),
                         labels = c("Gold negative", "Gold positive"))
  ) %>%
  filter(!is.na(year))

p <- ggplot(plot_df, aes(x = factor(year), fill = gold_label)) +
  geom_bar(position = "stack", width = 0.7) +
  scale_fill_manual(values = c("Gold negative" = "#c3c2b7", "Gold positive" = "#2a78d6")) +
  labs(x = "Publication year", y = "Number of papers", fill = NULL) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text.x = element_text(color = "#898781", angle = 45, hjust = 1),
    axis.text.y = element_text(color = "#898781"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    axis.title.x = element_text(margin = margin(t = 8)),
    axis.title.y = element_text(margin = margin(r = 8)),
    legend.position = "bottom"
  )

print(p)

dir.create("output/Visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/Visualizations/figure_publication_year_distribution.png",
  plot = p, width = 7, height = 4.5, dpi = 300, bg = "#fcfcfb"
)
