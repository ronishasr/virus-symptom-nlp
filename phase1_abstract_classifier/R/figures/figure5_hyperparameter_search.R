# Figure 5: Mean cross-validated F1 across the full 2x2x2x2 factorial
# hyperparameter grid evaluated in Phase 1 (manually labelled corpus)
# Search dimensions: embedding_dim x filters (facets) by kernel_size x dropout (tile grid)
# Input:  output/experiments/hyperparameter_search_cv_manual/results_table.csv
# Output: output/visualizations/figure5_hyperparameter_search.png

library(ggplot2)
library(dplyr)

# Load complete 16-combination grid-search output
grid <- read.csv("output/experiments/hyperparameter_search_cv_manual/results_table.csv")

# Rank by mean CV F1 and flag the two cells to call out
grid_plot <- grid %>%
  arrange(desc(CV_F1_mean)) %>%
  mutate(
    Rank = row_number(),
    Retained = embedding_dim == 64 & filters == 64 & kernel_size == 3 & dropout == 0.5,
    Highest = Rank == 1,
    # Facet labels: embedding dim as rows, filter count as columns
    Emb_label = paste("Embedding =", embedding_dim),
    Filt_label = paste("Filters =", filters),
    Kernel_label = factor(kernel_size, levels = c(3, 5)),
    Dropout_label = factor(dropout, levels = c(0.3, 0.5)),
    # Text color flips for legibility against the light-to-dark fill ramp
    norm_f1 = (CV_F1_mean - min(CV_F1_mean)) / (max(CV_F1_mean) - min(CV_F1_mean)),
    text_color = ifelse(norm_f1 > 0.5, "white", "#202020"),
    # Callout label tinted to match its own outline color, so the reader
    # links "Highest"/"Retained" to the ring color at a glance
    callout_label = ifelse(Highest, "Highest", "Retained"),
    callout_color = ifelse(Highest, "white", "white")
  )

# Check the ranking
grid_plot %>%
  select(Rank, embedding_dim, filters, kernel_size, dropout, CV_F1_mean) %>%
  print()

# 2x2 facet grid (embedding dim x filters), each panel a 2x2 tile grid
# (kernel size x dropout), fill = mean CV F1
p <- ggplot(grid_plot, aes(x = Kernel_label, y = Dropout_label)) +
  geom_tile(aes(fill = CV_F1_mean), color = "#fcfcfb", linewidth = 2.5) +
  geom_text(aes(label = sprintf("%.4f", CV_F1_mean), color = text_color),
            fontface = "bold", size = 3.6) +
  geom_text(
    data = filter(grid_plot, Highest | Retained),
    aes(label = callout_label, color = callout_color),
    fontface = "bold.italic", size = 3, nudge_y = -0.32
  ) +
  # Outline the highest-ranked and retained cells
  geom_tile(
    data = filter(grid_plot, Highest),
    fill = NA, color = "turquoise", linewidth = 1.3, width = 0.94, height = 0.94
  ) +
  geom_tile(
    data = filter(grid_plot, Retained),
    fill = NA, color = "#eb6834", linewidth = 1.3, width = 0.94, height = 0.94
  ) +
  facet_grid(rows = vars(Emb_label), cols = vars(Filt_label)) +
  scale_fill_gradient(low = "#ece8fa", high = "#4a3aa7", name = "Mean CV F1") +
  scale_color_identity() +
  scale_x_discrete(expand = expansion(add = 0.1)) +
  scale_y_discrete(expand = expansion(add = 0.1)) +
  coord_fixed() +
  labs(
    x = "Kernel size", y = "Dropout rate",
    caption = "Outline: Teal = highest mean F1 (rank 1)   |   orange = retained production configuration (rank 3)"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid = element_blank(),
    strip.background = element_rect(fill = "#f0efec", color = NA),
    strip.text = element_text(face = "bold", color = "#0b0b0b"),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#898781"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    axis.title.x = element_text(margin = margin(t = 8)),
    axis.title.y = element_text(margin = margin(r = 8)),
    legend.position = "right",
    legend.title = element_text(face = "bold", size = 11),
    plot.caption = element_text(color = "#52514e", size = 9, hjust = 0.5, margin = margin(t = 10))
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure5_hyperparameter_search.png",
  plot = p,
  width = 8,
  height = 7,
  dpi = 300,
  bg = "#fcfcfb"
)
