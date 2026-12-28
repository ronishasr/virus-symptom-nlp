# Figure (3.1.5): Zero-shot vs. joint training, matched comparison on the
# same 154 held-out target-virus papers (MERS-CoV + HCoV-HKU1 combined)
# Input:  output/cross_virus/combined_model_final/comparison_table.csv
# Output: output/visualizations/figure_zero_shot_vs_joint_comparison.png

library(ggplot2)
library(dplyr)
library(tidyr)

comparison <- read.csv("output/cross_virus/combined_model_final/comparison_table.csv")

# COMBINED row only: the matched 154-paper comparison, not the per-virus split
combined_row <- comparison %>% filter(virus == "COMBINED")

metrics <- c("Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC")

plot_data <- bind_rows(
  combined_row %>%
    select(all_of(paste0(metrics, "_zero_shot"))) %>%
    rename_with(~ metrics, everything()) %>%
    mutate(Training = "Zero-shot"),
  combined_row %>%
    select(all_of(paste0(metrics, "_joint"))) %>%
    rename_with(~ metrics, everything()) %>%
    mutate(Training = "Joint training")
) %>%
  pivot_longer(cols = all_of(metrics), names_to = "Metric", values_to = "Value") %>%
  mutate(
    Metric = factor(Metric, levels = metrics),
    Training = factor(Training, levels = c("Zero-shot", "Joint training"))
  )

p <- ggplot(plot_data, aes(x = Metric, y = Value, fill = Training)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65) +
  geom_text(
    aes(label = sprintf("%.3f", Value)),
    position = position_dodge(width = 0.75), vjust = -0.5, size = 3.2, color = "#0b0b0b"
  ) +
  scale_fill_manual(values = c("Zero-shot" = "#e87ba4", "Joint training" = "#eda100")) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, by = 0.2), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "Score",
       caption = "Matched comparison: n = 154 held-out target-virus papers (MERS-CoV and HCoV-HKU1 combined) evaluated by both models.") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line.x = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#898781"),
    axis.title.y = element_text(face = "bold", color = "#0b0b0b", margin = margin(r = 8)),
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.caption = element_text(color = "#52514e", size = 9, hjust = 0.5, margin = margin(t = 10))
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_zero_shot_vs_joint_comparison.png",
  plot = p, width = 9, height = 6, dpi = 300, bg = "#fcfcfb"
)
