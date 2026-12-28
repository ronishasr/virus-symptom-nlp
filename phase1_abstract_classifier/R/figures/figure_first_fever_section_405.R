# Figure (3.1.1): First canonical full-text section in which fever/fevers
# appears, among the 405 abstract-hidden fever-positive papers
# (Fever_MainText == 1, Fever_Abstract == 0).
#
# Input:  output/pmc_sars_cov2/phase1_first_fever_section_405.csv
# Output: output/visualizations/figure_first_fever_section_405.png

library(readr)
library(dplyr)
library(ggplot2)
library(scales)

first_sec <- read_csv("output/pmc_sars_cov2/phase1_first_fever_section_405.csv")

section_order <- c("Introduction", "Methods", "Results", "Discussion", "Conclusion", "Other", "None")

count_df <- first_sec %>%
  mutate(first_fever_section = factor(first_fever_section, levels = section_order)) %>%
  count(first_fever_section, .drop = FALSE) %>%
  mutate(pct = n / sum(n)) %>%
  arrange(n) %>%
  mutate(first_fever_section = factor(first_fever_section, levels = first_fever_section))

print(count_df)

# Cleveland dot plot: a point per category plus a thin guide line back to
# the axis, ranked by count -- no bars
p <- ggplot(count_df, aes(x = n, y = first_fever_section)) +
  geom_segment(aes(x = 0, xend = n, yend = first_fever_section),
               color = "#c3c2b7", linewidth = 0.6) +
  geom_point(size = 5, color = "#eb6834") +
  geom_text(aes(label = paste0(n, "  (", percent(pct, accuracy = 1), ")")),
            hjust = -0.25, size = 3.6, color = "#0b0b0b") +
  scale_x_continuous(limits = c(0, max(count_df$n) * 1.25), expand = c(0, 0)) +
  labs(
    x = "Number of papers (of 405 abstract-hidden fever-positive papers)",
    y = NULL
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line.x = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#0b0b0b", size = 11.5),
    axis.title.x = element_text(face = "bold", color = "#0b0b0b", margin = margin(t = 10)),
    plot.margin = margin(t = 12, r = 30, b = 8, l = 8)
  )

print(p)

dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_first_fever_section_405.png",
  plot = p, width = 8.5, height = 5, dpi = 300, bg = "#fcfcfb"
)
