# Figure: Training and validation trajectories during the inner epoch-selection
# fit for the automatically labelled Phase 1 corpus.
#
# IMPORTANT: this is the INNER epoch-selection run (temp_model, with a held-out
# inner validation split and early stopping), not the fresh final model, which
# was retrained on the complete 80% partition for a fixed BEST_EPOCH epochs
# with no validation data. Use history_epoch_selection.rds, not
# history_final_full80.rds, per model_train_evaluate_corrected.R.
#
# Input:  output/model_Fever_MainText_pmc/history_epoch_selection.rds
# Output: output/visualizations/figure_training_curves_epoch_selection.png

library(dplyr)
library(tidyr)
library(ggplot2)

history <- readRDS("output/model_Fever_MainText_pmc/history_epoch_selection.rds")

# See what was saved
print(names(history$metrics))

# Epoch at which validation loss reached its minimum (weights restored here
# by early stopping, and the epoch count subsequently fixed for the final fit)
best_epoch <- which.min(history$metrics$val_loss)
message("Best epoch (min validation loss): ", best_epoch)

# Wide table: one row per epoch, one column per metric x split
metrics_wide <- data.frame(
  epoch                = seq_along(history$metrics$loss),
  Loss_Train           = history$metrics$loss,
  Loss_Validation      = history$metrics$val_loss,
  Accuracy_Train       = history$metrics$accuracy,
  Accuracy_Validation  = history$metrics$val_accuracy,
  AUC_Train            = history$metrics$auc,
  AUC_Validation       = history$metrics$val_auc
)

# Long format for faceting: one panel per metric, train vs validation lines
metrics_long <- metrics_wide %>%
  pivot_longer(
    cols = -epoch,
    names_to = c("Metric", "Split"),
    names_sep = "_",
    values_to = "Value"
  ) %>%
  mutate(Metric = factor(Metric, levels = c("Loss", "Accuracy", "AUC")))

p <- ggplot(metrics_long, aes(x = epoch, y = Value, color = Split, linetype = Split)) +
  geom_vline(xintercept = best_epoch, linetype = "dashed", linewidth = 0.6, color = "#898781") +
  geom_line(linewidth = 1) +
  geom_point(size = 1.6) +
  facet_wrap(~ Metric, scales = "free_y", nrow = 1) +
  scale_color_manual(values = c("Train" = "#2a78d6", "Validation" = "#eb6834")) +
  scale_linetype_manual(values = c("Train" = "solid", "Validation" = "dashed")) +
  scale_x_continuous(breaks = seq(1, max(metrics_long$epoch), by = 1)) +
  labs(
    x = "Epoch", y = NULL,
    caption = paste0("Dashed vertical line: epoch ", best_epoch,
                      ", corresponding to the minimum validation loss and the",
                      "selected training duration for the fresh final model.")
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#e1e0d9", linewidth = 0.4),
    strip.background = element_rect(fill = "#f0efec", color = NA),
    strip.text = element_text(face = "bold", color = "#0b0b0b"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.caption = element_text(color = "#52514e", size = 9, hjust = 0.5, margin = margin(t = 10))
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_training_curves_epoch_selection.png",
  plot = p, width = 10, height = 4.5, dpi = 300, bg = "#fcfcfb"
)
