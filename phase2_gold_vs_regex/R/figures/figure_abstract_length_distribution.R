# Figure (3.2.2): Distribution of BiomedBERT-tokenised abstract length,
# all 600 Phase 2 papers, with the 512-token input limit marked
# Input:  output/abstract_length_audit.csv
# Output: output/Visualizations/figure_abstract_length_distribution.png

library(readr)
library(ggplot2)

df <- read_csv("output/abstract_length_audit.csv")

TOKEN_LIMIT <- 512

p <- ggplot(df, aes(x = token_length)) +
  geom_histogram(binwidth = 50, boundary = 0, fill = "#2a78d6", color = "#fcfcfb") +
  geom_vline(xintercept = TOKEN_LIMIT, linetype = "dashed", linewidth = 0.7, color = "#898781") +
  annotate("text", x = TOKEN_LIMIT + 15, y = Inf, label = "512-token limit",
           vjust = 2, hjust = 0, color = "#52514e", size = 3.6) +
  labs(x = "BiomedBERT tokenised abstract length", y = "Number of abstracts") +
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
    axis.title.y = element_text(margin = margin(r = 8))
  )

print(p)

# Export high-resolution PNG and TIFF for the thesis
dir.create("output/Visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/Visualizations/figure_abstract_length_distribution.png",
  plot = p, width = 7, height = 4.5, dpi = 300, bg = "#fcfcfb"
)
ggsave(
  "output/Visualizations/figure_abstract_length_distribution.tiff",
  plot = p, width = 7, height = 4.5, dpi = 300, compression = "lzw", bg = "#fcfcfb"
)
