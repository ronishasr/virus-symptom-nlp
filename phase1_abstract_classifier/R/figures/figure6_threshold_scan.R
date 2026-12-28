# Figure 6: F1, precision and recall across the out-of-fold threshold scan,
# automatically labelled PMC Phase 1 corpus, with the selected threshold marked
# Input:  output/model_Fever_MainText_pmc/threshold_scan_oof.csv
# Output: output/visualizations/figure6_threshold_scan.png

library(ggplot2)
library(dplyr)
library(tidyr)

scan <- read.csv("output/model_Fever_MainText_pmc/threshold_scan_oof.csv")

SELECTED_THRESHOLD <- 0.39

# Long format: one row per threshold x metric, for a three-line plot
scan_long <- scan %>%
  select(threshold, F1, precision, recall) %>%
  pivot_longer(cols = c(F1, precision, recall), names_to = "Metric", values_to = "Value") %>%
  mutate(Metric = recode(Metric, F1 = "F1", precision = "Precision", recall = "Recall"),
         Metric = factor(Metric, levels = c("F1", "Precision", "Recall")))

p <- ggplot(scan_long, aes(x = threshold, y = Value, color = Metric)) +
  geom_vline(xintercept = SELECTED_THRESHOLD, linetype = "dashed",
             linewidth = 0.6, color = "#898781") +
  geom_line(linewidth = 1) +
  annotate("text", x = SELECTED_THRESHOLD + 0.02, y = 0.05,
           label = paste0("Selected threshold = ", SELECTED_THRESHOLD),
           hjust = 0, color = "#52514e", size = 3.6) +
  scale_color_manual(values = c("F1" = "#2a78d6", "Precision" = "#eb6834", "Recall" = "#1baf7a")) +
  scale_x_continuous(breaks = seq(0, 1, by = 0.1)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, by = 0.2)) +
  labs(x = "Decision threshold", y = "Score") +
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
    legend.title = element_blank()
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure6_threshold_scan.png",
  plot = p, width = 7, height = 5, dpi = 300, bg = "#fcfcfb"
)
