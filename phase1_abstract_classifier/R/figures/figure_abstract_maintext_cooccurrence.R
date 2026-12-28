# Figure 3: Co-occurrence of abstract-level and main-text fever mentions
# Input: data/CoV_Fever_TrainingData_v4.csv (n = 1591)
# Output: output/visualizations/figure3_abstract_maintext_cooccurrence.png

library(ggplot2)
library(dplyr)

# Load labelled corpus
data <- read.csv("data/CoV_Fever_TrainingData_v4.csv", stringsAsFactors = FALSE)

# Recode 0/1 flags to readable factor levels for plotting
data <- data %>%
  mutate(
    Abstract = factor(Fever_Abstract, levels = c(0, 1), labels = c("Absent", "Present")),
    MainText = factor(Fever_MainText, levels = c(0, 1), labels = c("Absent", "Present"))
  )

n_total <- nrow(data)

# Build 2x2 contingency table with counts and percentages of the full corpus
tile_data <- data %>%
  count(Abstract, MainText, name = "n") %>%
  mutate(
    pct = n / n_total * 100,
    label = sprintf("%d\n(%.1f%%)", n, pct),
    highlight = Abstract == "Absent" & MainText == "Present"
  )

# Small caption explaining why the highlighted cell matters, nudged below its count
callout_data <- tile_data %>%
  filter(highlight) %>%
  mutate(callout = "Positive full-text label,\nno abstract mention")

# Tile plot: abstract mention (rows) x main-text mention (columns)
p <- ggplot(tile_data, aes(x = MainText, y = Abstract, fill = n)) +
  geom_tile(aes(color = highlight, linewidth = highlight), width = 0.95, height = 0.95) +
  geom_text(aes(label = label), color = "white", fontface = "bold", size = 5) +
  geom_text(data = callout_data, aes(label = callout),
            color = "white", fontface = "italic", size = 2.8, nudge_y = -0.3) +
  scale_fill_gradient(low = "#6BAED6", high = "#08306B", guide = "none") +
  scale_color_manual(values = c("TRUE" = "#D62728", "FALSE" = NA), guide = "none") +
  scale_linewidth_manual(values = c("TRUE" = 1.4, "FALSE" = 0), guide = "none") +
  labs(
    x = "Fever mention in main text",
    y = "Fever mention in abstract"
  ) +
  # shrink the default 0.6-unit discrete-axis padding that was pushing the
  # tick labels away from the tiles regardless of margin settings
  scale_x_discrete(expand = expansion(add = 0.1)) +
  scale_y_discrete(expand = expansion(add = 0.1)) +
  coord_fixed() +
  theme_minimal(base_size = 13) +
  theme(
    panel.grid = element_blank(),
    # kill the reserved tick-mark space that was padding out the box-to-label gap
    axis.ticks.length = unit(0, "pt"),
    # matching, tight margins so box-to-label and label-to-title gaps are equal
    axis.title.x = element_text(face = "bold", size = 14, margin = margin(t = 4)),
    axis.title.y = element_text(face = "bold", size = 14, margin = margin(r = 4)),
    axis.text.x = element_text(size = 13, color = "grey30", margin = margin(t = 2)),
    # turn the Present/Absent tick labels upright so they face the tiles
    axis.text.y = element_text(size = 13, color = "grey30", margin = margin(r = 2),
                                angle = 90, hjust = 0.5, vjust = 0.5)
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave("output/visualizations/figure3_abstract_maintext_cooccurrence.png",
       plot = p, width = 6, height = 6, dpi = 300)

# Print the underlying counts for the caption
print(tile_data %>% select(Abstract, MainText, n, pct))
