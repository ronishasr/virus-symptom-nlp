# Figure (bridges Phase 1 -> Phase 2): Gold-label composition across the
# four Abstract x full-text-Regex fever-presence groups, 600-paper Phase 2
# study set.
#
# Reconstructed directly from the source files (not from any model-output
# file), joined on pmid, replicating the verified chain:
#   Phase 1 automatic corpus (1,591 papers): abstract fever presence
#     (Fever_Abstract) and full-text Regex fever presence (Fever_MainText).
#   Phase 2 Gold-labelled study set (600 papers): Fever_MainText_Gold and
#     Fever_MainText_Regex, joined back to Phase 1 by pmid.
#   Verified: 600/600 matched, 0 missing; Phase 1 Fever_MainText and
#     Phase 2 Fever_MainText_Regex agree on all 600 papers (0 mismatches),
#     confirming the Phase 2 Regex label was inherited unchanged from the
#     Phase 1 automatic corpus.
#
# Input:  output/pmc_sars_cov2/pmc_sars_dataset.rds (Tokenizer project)
#         ../Tokenizer_Phase2_GoldenLabels/data/CoV_Fever_GoldenLabels.csv
# Output: output/visualizations/figure_gold_composition_by_abstract_regex_group.png

library(dplyr)
library(readr)
library(ggplot2)
library(scales)

dat <- readRDS("output/pmc_sars_cov2/pmc_sars_dataset.rds") %>%
  mutate(pmid = as.character(pmid)) %>%
  select(pmid, Fever_Abstract, Fever_MainText)

gold600 <- read_csv("../Tokenizer_Phase2_GoldenLabels/data/CoV_Fever_GoldenLabels.csv") %>%
  mutate(pmid = as.character(pmid))

analysis600 <- gold600 %>%
  left_join(dat, by = "pmid")

stopifnot(nrow(analysis600) == 600)
stopifnot(n_distinct(analysis600$pmid) == 600)
stopifnot(sum(is.na(analysis600$Fever_MainText)) == 0)
stopifnot(sum(analysis600$Fever_MainText != analysis600$Fever_MainText_Regex) == 0)
message("All integrity checks passed: 600/600 matched, Phase 1/Phase 2 Regex labels agree on every paper.")

# =============================================================================
# Build the four Abstract x Regex groups, stacked by Gold label
# =============================================================================

group_labels <- c(
  "0_0" = "Abstract absent\nRegex absent",
  "0_1" = "Abstract absent\nRegex present",
  "1_0" = "Abstract present\nRegex absent",
  "1_1" = "Abstract present\nRegex present"
)
group_order <- group_labels[c("0_0", "0_1", "1_0", "1_1")]

plot_df <- analysis600 %>%
  mutate(
    group_key = paste(Fever_Abstract, Fever_MainText, sep = "_"),
    group = factor(group_labels[group_key], levels = group_order),
    gold = factor(Fever_MainText_Gold, levels = c(1, 0),
                  labels = c("Gold positive", "Gold negative")),
    highlight = group_key == "0_1"
  ) %>%
  count(group, highlight, gold) %>%
  group_by(group) %>%
  mutate(group_n = sum(n), prop = n / group_n) %>%
  ungroup() %>%
  # the highlighted bar gets "n (pct%)" -- it's the main result; the other
  # three keep a plain count so the reader's eye lands on this one
  mutate(bar_label = if_else(highlight, paste0(n, " (", percent(prop, accuracy = 0.1), ")"), as.character(n)))

print(plot_df %>% select(group, gold, n, group_n, prop))

group_totals <- plot_df %>% distinct(group, group_n, highlight)

gold_colors <- c("Gold positive" = "#1baf7a", "Gold negative" = "#e87ba4")

# Bar geometry, computed explicitly (not overlaid via a second geom_col) so
# the highlight rectangle lines up exactly on the 0-1 stack with no overshoot
bar_width <- 0.62
highlight_x <- as.numeric(filter(group_totals, highlight)$group)

p <- ggplot(plot_df, aes(x = group, y = prop, fill = gold)) +
  geom_col(width = bar_width, color = "#fcfcfb", linewidth = 1.2) +
  annotate(
    "rect",
    xmin = highlight_x - bar_width / 2, xmax = highlight_x + bar_width / 2,
    ymin = 0, ymax = 1,
    fill = NA, color = "#d03b3b", linewidth = 1.1
  ) +
  geom_text(
    aes(label = bar_label, color = gold == "Gold negative"),
    position = position_stack(vjust = 0.5), size = 4, fontface = "bold", show.legend = FALSE
  ) +
  geom_text(
    data = group_totals,
    aes(x = group, y = -0.06, label = paste0("n = ", group_n)),
    inherit.aes = FALSE, size = 3.6, color = "#52514e", fontface = "italic"
  ) +
  scale_fill_manual(values = gold_colors, name = NULL) +
  scale_color_manual(values = c("TRUE" = "#0b0b0b", "FALSE" = "white"), guide = "none") +
  scale_y_continuous(labels = percent_format(accuracy = 1), breaks = seq(0, 1, 0.25),
                      expand = expansion(mult = c(0.08, 0.03))) +
  labs(x = NULL, y = "Proportion of papers") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line.y = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text.x = element_text(color = "#0b0b0b", size = 10.5, lineheight = 0.9),
    axis.text.y = element_text(color = "#898781"),
    axis.title.y = element_text(face = "bold", color = "#0b0b0b", margin = margin(r = 8)),
    legend.position = "top"
  )

print(p)

dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_gold_composition_by_abstract_regex_group.png",
  plot = p, width = 9, height = 6.5, dpi = 300, bg = "#fcfcfb"
)
