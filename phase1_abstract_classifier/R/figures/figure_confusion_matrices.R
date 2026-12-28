# Figure: Held-out confusion matrices, both Phase 1 corpora, side by side
# Panel A - Automatically labelled PMC (threshold 0.39)
# Panel B - Manually labelled (threshold 0.44)
# Input:  output/model_Fever_MainText_pmc/final_predictions.csv
#         output/model_Fever_MainText_manual/final_predictions.csv
# Output: output/visualizations/figure_confusion_matrices.png

library(ggplot2)
library(dplyr)

# Load held-out test predictions for both corpora
pmc_pred    <- read.csv("output/model_Fever_MainText_pmc/final_predictions.csv") %>%
  mutate(Corpus = "Automatically labelled PMC (threshold = 0.39)")
manual_pred <- read.csv("output/model_Fever_MainText_manual/final_predictions.csv") %>%
  mutate(Corpus = "Manually labelled (threshold = 0.44)")

preds <- bind_rows(pmc_pred, manual_pred) %>%
  mutate(Corpus = factor(Corpus, levels = c(
    "Automatically labelled PMC (threshold = 0.39)",
    "Manually labelled (threshold = 0.44)"
  )))

# Confusion matrix counts, computed from the actual predictions (not hardcoded)
conf_data <- preds %>%
  mutate(
    Actual    = factor(true_label, levels = c(1, 0), labels = c("Positive", "Negative")),
    Predicted = factor(pred_label, levels = c(0, 1), labels = c("Negative", "Positive"))
  ) %>%
  count(Corpus, Actual, Predicted, name = "n") %>%
  group_by(Corpus) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  mutate(
    label = sprintf("%d\n(%.1f%%)", n, pct),
    is_correct = (Actual == "Positive" & Predicted == "Positive") |
                 (Actual == "Negative" & Predicted == "Negative")
  )

print(conf_data %>% select(Corpus, Actual, Predicted, n))

p <- ggplot(conf_data, aes(x = Predicted, y = Actual, fill = is_correct)) +
  geom_tile(color = "#fcfcfb", linewidth = 2.5) +
  geom_text(aes(label = label), color = "white", fontface = "bold", size = 4.2) +
  facet_wrap(~ Corpus) +
  scale_fill_manual(values = c("TRUE" = "#2a78d6", "FALSE" = "#eb6834"), guide = "none") +
  scale_x_discrete(expand = expansion(add = 0.1)) +
  scale_y_discrete(expand = expansion(add = 0.1)) +
  coord_fixed() +
  labs(x = "Predicted label", y = "Actual label") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid = element_blank(),
    strip.background = element_rect(fill = "#f0efec", color = NA),
    strip.text = element_text(face = "bold", color = "#0b0b0b", size = 10.5),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#898781"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    axis.title.x = element_text(margin = margin(t = 8)),
    axis.title.y = element_text(margin = margin(r = 8)),
    panel.spacing = unit(1.5, "lines")
  )

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_confusion_matrices.png",
  plot = p, width = 10, height = 5.5, dpi = 300, bg = "#fcfcfb"
)
