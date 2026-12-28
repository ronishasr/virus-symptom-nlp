# Figure (3.2.2), two panels:
# A. Histogram of BiomedBERT tokenised abstract length, all 600 papers, 512-token cutoff marked.
# B. Among the 80 truncated abstracts, where their literal fever/fevers mentions fall
#    relative to that cutoff (No fever mention | Retained only | Retained + truncated | Truncated only).
#
# Panel B requires bert/truncated_fever_position_audit.py to have been run first
# (py -3 bert/truncated_fever_position_audit.py), which produces
# output/truncated_fever_position_audit.csv from the real BiomedBERT tokenizer's
# token offsets -- not something derivable from token_length alone.
#
# Input:  output/abstract_length_audit.csv
#         output/truncated_fever_position_audit.csv
# Output: output/Visualizations/figure_abstract_length_and_truncation.png

library(readr)
library(dplyr)
library(ggplot2)

if (!requireNamespace("patchwork", quietly = TRUE)) install.packages("patchwork")
library(patchwork)

TOKEN_LIMIT <- 512

# =============================================================================
# Panel A -- token-length histogram, all 600 papers
# =============================================================================

length_audit <- read_csv("output/abstract_length_audit.csv")

panel_a <- ggplot(length_audit, aes(x = token_length)) +
  geom_histogram(binwidth = 50, boundary = 0, fill = "#2a78d6", color = "#fcfcfb") +
  geom_vline(xintercept = TOKEN_LIMIT, linetype = "dashed", linewidth = 0.7, color = "#898781") +
  annotate("text", x = TOKEN_LIMIT + 15, y = Inf, label = "512-token limit",
           vjust = 2, hjust = 0, color = "#52514e", size = 3.4) +
  labs(x = "BiomedBERT tokenised abstract length", y = "Number of abstracts",
       tag = "A") +
  theme_minimal(base_size = 12) +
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
    plot.tag = element_text(face = "bold", size = 14)
  )

# =============================================================================
# Panel B -- among the 80 truncated abstracts, where their fever/fevers
# mentions fall relative to the 512-token cutoff
# =============================================================================

position_audit <- read_csv("output/truncated_fever_position_audit.csv")

# Ordered risk gradient, not an arbitrary categorical palette: these four
# categories form a spectrum from "not applicable" to "BERT never saw the
# mention", so color intensity tracks that ordering instead of using four
# unrelated hues.
category_levels <- c("No fever mention", "Retained only", "Retained + truncated", "Truncated only")
category_colors <- c(
  "No fever mention"      = "#c3c2b7",
  "Retained only"         = "#2a78d6",
  "Retained + truncated"  = "#eb6834",
  "Truncated only"        = "#d03b3b"
)

cat_counts <- position_audit %>%
  mutate(category = factor(category, levels = rev(category_levels))) %>%
  count(category, .drop = FALSE) %>%
  mutate(pct = n / sum(n) * 100)

panel_b <- ggplot(cat_counts, aes(x = category, y = n, fill = category)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = sprintf("%d  (%.0f%%)", n, pct)),
            hjust = -0.08, size = 3.8, color = "#0b0b0b") +
  scale_fill_manual(values = category_colors, guide = "none") +
  scale_y_continuous(limits = c(0, max(cat_counts$n) * 1.28), expand = c(0, 0)) +
  coord_flip(clip = "off") +
  labs(x = NULL, y = "Number of truncated abstracts (of 80)", tag = "B") +
  theme_minimal(base_size = 12) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line.x = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#0b0b0b", size = 11),
    axis.title.x = element_text(face = "bold", color = "#0b0b0b", margin = margin(t = 8)),
    plot.tag = element_text(face = "bold", size = 14),
    plot.margin = margin(t = 5, r = 20, b = 5, l = 5)
  )

# =============================================================================
# Combine
# =============================================================================

p <- panel_a + panel_b + plot_layout(widths = c(1.1, 1))

print(p)

dir.create("output/Visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/Visualizations/figure_abstract_length_and_truncation.png",
  plot = p, width = 12, height = 5, dpi = 300, bg = "#fcfcfb"
)
